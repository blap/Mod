#!/usr/bin/env python
"""
Unified Test Runner for Qwen3-VL-2B.
Consolidated from 4 redundant runners.

Usage:
    python run_tests.py              # Run all tests
    python run_tests.py -v           # Verbose output
    python run_tests.py -p test_*    # Custom pattern
    python run_tests.py -t 300       # 5 minute timeout
    python run_tests.py -f           # Fail fast
    python run_tests.py -o results   # Custom output dir
"""
from inference_pio.models.qwen3_vl_2b.tests.utils.report_generator import (
    generate_test_report,
)
from inference_pio.models.qwen3_vl_2b.tests.constants import (
    DEFAULT_PATTERN,
    DEFAULT_TIMEOUT,
    DEFAULT_VERBOSITY,
    OUTPUT_DIR_TEST_RESULTS,
)
import argparse
import os
import sys
import time
import unittest

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))


class TestRunner:
    """Unified test runner with configurable options."""

    def __init__(
        self,
        pattern: str = DEFAULT_PATTERN,
        verbosity: int = DEFAULT_VERBOSITY,
        timeout: int = DEFAULT_TIMEOUT,
        fail_fast: bool = False,
        output_dir: str = OUTPUT_DIR_TEST_RESULTS,
    ):
        """
        Initialize test runner.

        Args:
            pattern: Test file pattern to match
            verbosity: Output verbosity level (0-2)
            timeout: Test timeout in seconds
            fail_fast: Stop on first failure
            output_dir: Directory for test reports
        """
        self.pattern = pattern
        self.verbosity = verbosity
        self.timeout = timeout
        self.fail_fast = fail_fast
        self.output_dir = output_dir

    def discover_tests(self, start_dir: str) -> unittest.TestSuite:
        """
        Discover tests in directory.

        Args:
            start_dir: Directory to start discovery from

        Returns:
            Test suite with discovered tests
        """
        loader = unittest.TestLoader()
        loader.testNamePatterns = self.pattern
        return loader.discover(start_dir, pattern=self.pattern)

    def count_tests(self, suite: unittest.TestSuite) -> int:
        """
        Count total tests in suite.

        Args:
            suite: Test suite to count

        Returns:
            Number of tests in suite
        """
        count = 0
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                count += self.count_tests(item)
            else:
                count += 1
        return count

    def run(self, start_dir: str) -> unittest.TestResult:
        """
        Discover and run tests.

        Args:
            start_dir: Directory to start discovery from

        Returns:
            Test result object
        """
        print(f"Discovering tests in {start_dir}...")
        suite = self.discover_tests(start_dir)

        test_count = self.count_tests(suite)
        print(f"Found {test_count} tests")

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Run tests
        print(f"\nRunning tests with timeout={self.timeout}s...")
        start_time = time.time()

        runner = unittest.TextTestRunner(
            verbosity=self.verbosity,
            failfast=self.fail_fast,
        )
        result = runner.run(suite)

        elapsed = time.time() - start_time

        # Generate report
        self.generate_report(result, elapsed)

        return result

    def generate_report(
        self,
        result: unittest.TestResult,
        elapsed: float,
    ) -> None:
        """
        Generate test report in JSON and TXT formats.

        Args:
            result: Test result object
            elapsed: Elapsed time in seconds
        """
        generate_test_report(
            result=result,
            elapsed=elapsed,
            output_dir=self.output_dir,
        )


def main() -> int:
    """
    Main entry point.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    parser = argparse.ArgumentParser(
        description="Qwen3-VL-2B Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_tests.py                  # Run all tests
    python run_tests.py -v               # Verbose output
    python run_tests.py unit/            # Run only unit tests
    python run_tests.py -t 300 -f        # 5min timeout, fail fast
        """,
    )
    parser.add_argument(
        "start_dir",
        nargs="?",
        default=".",
        help="Directory to start test discovery (default: current dir)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Verbose output (verbosity level 2)"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Quiet output (verbosity level 0)"
    )
    parser.add_argument(
        "-p",
        "--pattern",
        default=DEFAULT_PATTERN,
        help=f"Test file pattern (default: {DEFAULT_PATTERN})",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Test timeout in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument("-f", "--fail-fast", action="store_true", help="Stop on first failure")
    parser.add_argument(
        "-o",
        "--output",
        default=OUTPUT_DIR_TEST_RESULTS,
        help=f"Output directory for reports (default: {OUTPUT_DIR_TEST_RESULTS})",
    )

    args = parser.parse_args()

    # Determine verbosity
    if args.quiet:
        verbosity = 0
    elif args.verbose:
        verbosity = 2
    else:
        verbosity = 1

    runner = TestRunner(
        pattern=args.pattern,
        verbosity=verbosity,
        timeout=args.timeout,
        fail_fast=args.fail_fast,
        output_dir=args.output,
    )

    result = runner.run(args.start_dir)

    # Exit with appropriate code
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
