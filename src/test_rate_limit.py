#!/usr/bin/env python
"""
Test Olympedia rate limiting behavior.

Makes a series of requests with varying delays to determine:
- How many requests we can make before getting rate limited
- What delay is safe to avoid 429 errors
"""

import sys
import time
from datetime import datetime

import requests

TEST_URLS = [
    "https://www.olympedia.org/results/1460",  # 2002 Alpine Skiing Downhill Men
    "https://www.olympedia.org/results/1461",  # 2002 Alpine Skiing Super G Men
    "https://www.olympedia.org/results/1462",  # 2002 Alpine Skiing Giant Slalom Men
    "https://www.olympedia.org/results/1465",  # 2002 Alpine Skiing Slalom Men
    "https://www.olympedia.org/results/1468",  # 2002 Alpine Skiing Combined Men
]

USER_AGENT = "OlympediaDataCollector/1.0 (Winter Olympics Fantasy Draft Research)"


def test_burst_requests(delay_seconds: float, num_requests: int = 10) -> dict:
    """
    Test making burst requests with a given delay.

    Returns dict with:
    - delay: delay used
    - num_requests: number attempted
    - succeeded: number that succeeded (200)
    - rate_limited: number that got 429
    - errors: number with other errors
    - time_taken: total time in seconds
    """
    print(f"\nTesting {num_requests} requests with {delay_seconds}s delay...")
    print(f"Start time: {datetime.now().strftime('%H:%M:%S')}")

    headers = {"User-Agent": USER_AGENT}
    succeeded = 0
    rate_limited = 0
    errors = 0

    start_time = time.time()

    for i in range(num_requests):
        url = TEST_URLS[i % len(TEST_URLS)]

        try:
            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code == 200:
                succeeded += 1
                print(f"  [{i+1}/{num_requests}] ✓ 200 OK ({len(response.content)} bytes)")
            elif response.status_code == 429:
                rate_limited += 1
                print(f"  [{i+1}/{num_requests}] ✗ 429 RATE LIMITED")
                # Check for Retry-After header
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    print(f"    Retry-After header: {retry_after}s")
            else:
                errors += 1
                print(f"  [{i+1}/{num_requests}] ✗ {response.status_code}")

        except requests.RequestException as e:
            errors += 1
            print(f"  [{i+1}/{num_requests}] ✗ Error: {e}")

        # Wait before next request (except on last iteration)
        if i < num_requests - 1:
            time.sleep(delay_seconds)

    time_taken = time.time() - start_time

    print(f"End time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"Time taken: {time_taken:.1f}s")

    return {
        "delay": delay_seconds,
        "num_requests": num_requests,
        "succeeded": succeeded,
        "rate_limited": rate_limited,
        "errors": errors,
        "time_taken": time_taken,
    }


def main():
    """Run rate limit tests with different delays."""
    print("=" * 70)
    print("Olympedia Rate Limit Test")
    print("=" * 70)

    # Test different delays
    test_configs = [
        (0.5, 10),  # 0.5 second delay, 10 requests
        (1.0, 10),  # 1 second delay, 10 requests
        (2.0, 10),  # 2 second delay, 10 requests
        (3.0, 5),   # 3 second delay, 5 requests (shorter to save time)
    ]

    results = []

    for delay, num_requests in test_configs:
        result = test_burst_requests(delay, num_requests)
        results.append(result)

        # If we got rate limited, wait before next test
        if result["rate_limited"] > 0:
            print(f"\nGot rate limited. Waiting 30 seconds before next test...")
            time.sleep(30)
        else:
            # Small pause between tests
            time.sleep(5)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Delay':<10} {'Requests':<10} {'Success':<10} {'Rate Limited':<15} {'Success Rate':<15}")
    print("-" * 70)

    for r in results:
        success_rate = (r["succeeded"] / r["num_requests"]) * 100
        print(
            f"{r['delay']:<10.1f} {r['num_requests']:<10} {r['succeeded']:<10} "
            f"{r['rate_limited']:<15} {success_rate:<15.1f}%"
        )

    # Recommendation
    print("\n" + "=" * 70)
    print("RECOMMENDATION")
    print("=" * 70)

    # Find minimum delay with 100% success
    safe_delay = None
    for r in results:
        if r["rate_limited"] == 0 and r["errors"] == 0:
            if safe_delay is None or r["delay"] < safe_delay:
                safe_delay = r["delay"]

    if safe_delay:
        print(f"Minimum safe delay: {safe_delay} seconds")
        print(f"Recommended delay: {safe_delay + 0.5} seconds (with safety margin)")
        print(f"\nUpdate config.yml:")
        print(f"  rate_limit_seconds: {safe_delay + 0.5}")
    else:
        print("Could not determine safe delay - all tests experienced rate limiting.")
        print("Recommendation: Use 3+ second delay and monitor for 429 errors.")

    print("\nNote: Rate limits may be based on:")
    print("  - Requests per minute/hour (time window)")
    print("  - Burst detection (too many requests too quickly)")
    print("  - IP-based throttling")


if __name__ == "__main__":
    main()
