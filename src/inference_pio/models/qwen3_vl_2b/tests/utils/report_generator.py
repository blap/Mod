"""
Test report generator for Qwen3-VL-2B tests.
Consolidated from 3 redundant implementations.
"""

import json
import os
import unittest
from datetime import datetime
from typing import Any, Dict, List, Optional


def generate_test_report(
    result: unittest.TestResult,
    elapsed: float,
    output_dir: str,
    formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Generate test report in multiple formats.

    Args:
        result: Test result from unittest
        elapsed: Elapsed time in seconds
        output_dir: Directory to save reports
        formats: List of formats ('json', 'txt', 'html')

    Returns:
        Report data as dictionary
    """
    if formats is None:
        formats = ["json", "txt"]

    # Create report data
    report_data: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "elapsed": elapsed,
        "tests_run": result.testsRun,
        "passed": result.testsRun - len(result.failures) - len(result.errors),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "success_rate": (
            (result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100
            if result.testsRun > 0
            else 0
        ),
        "failures_details": [
            {"test": str(test), "error": str(error)} for test, error in result.failures
        ],
        "errors_details": [
            {"test": str(test), "error": str(error)} for test, error in result.errors
        ],
    }

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate reports in requested formats
    generated_files: List[str] = []

    if "json" in formats:
        json_path = os.path.join(output_dir, "test_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        generated_files.append(json_path)

    if "txt" in formats:
        txt_path = os.path.join(output_dir, "test_report.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(format_text_report(report_data))
        generated_files.append(txt_path)

    if "html" in formats:
        html_path = os.path.join(output_dir, "test_report.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(format_html_report(report_data))
        generated_files.append(html_path)

    # Print summary
    print_summary(report_data, generated_files)

    return report_data


def format_text_report(report_data: Dict[str, Any]) -> str:
    """
    Format report as plain text.

    Args:
        report_data: Report data dictionary

    Returns:
        Formatted text report
    """
    lines: List[str] = [
        "=" * 80,
        "QWEN3-VL-2B TEST REPORT",
        "=" * 80,
        f"Timestamp: {report_data['timestamp']}",
        f"Elapsed: {report_data['elapsed']:.2f}s",
        "",
        "RESULTS:",
        f"  Tests Run: {report_data['tests_run']}",
        f"  Passed: {report_data['passed']}",
        f"  Failed: {report_data['failures']}",
        f"  Errors: {report_data['errors']}",
        f"  Skipped: {report_data['skipped']}",
        f"  Success Rate: {report_data['success_rate']:.1f}%",
        "",
    ]

    if report_data["failures"] > 0:
        lines.append("FAILURES:")
        for failure in report_data["failures_details"]:
            lines.append(f"  - {failure['test']}")
            lines.append(f"    {failure['error']}")
        lines.append("")

    if report_data["errors"] > 0:
        lines.append("ERRORS:")
        for error in report_data["errors_details"]:
            lines.append(f"  - {error['test']}")
            lines.append(f"    {error['error']}")
        lines.append("")

    lines.append("=" * 80)

    return "\n".join(lines)


def format_html_report(report_data: Dict[str, Any]) -> str:
    """
    Format report as HTML.

    Args:
        report_data: Report data dictionary

    Returns:
        Formatted HTML report
    """
    failures_html = format_failures_html(report_data)
    errors_html = format_errors_html(report_data)

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Qwen3-VL-2B Test Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #333; }}
        .summary {{ background: #f5f5f5; padding: 20px; border-radius: 5px; }}
        .passed {{ color: green; }}
        .failed {{ color: red; }}
        .errors {{ color: orange; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
    </style>
</head>
<body>
    <h1>Qwen3-VL-2B Test Report</h1>
    <div class="summary">
        <h2>Summary</h2>
        <p><strong>Timestamp:</strong> {report_data['timestamp']}</p>
        <p><strong>Elapsed:</strong> {report_data['elapsed']:.2f}s</p>
        <p><strong>Tests Run:</strong> {report_data['tests_run']}</p>
        <p><strong class="passed">Passed:</strong> {report_data['passed']}</p>
        <p><strong class="failed">Failed:</strong> {report_data['failures']}</p>
        <p><strong class="errors">Errors:</strong> {report_data['errors']}</p>
        <p><strong>Skipped:</strong> {report_data['skipped']}</p>
        <p><strong>Success Rate:</strong> {report_data['success_rate']:.1f}%</p>
    </div>

    {failures_html}
    {errors_html}
</body>
</html>
"""
    return html


def format_failures_html(report_data: Dict[str, Any]) -> str:
    """
    Format failures as HTML table.

    Args:
        report_data: Report data dictionary

    Returns:
        HTML table of failures
    """
    if report_data["failures"] == 0:
        return ""

    html = """
    <h2>Failures</h2>
    <table>
        <tr><th>Test</th><th>Error</th></tr>
"""
    for failure in report_data["failures_details"]:
        html += f"""
        <tr>
            <td>{failure['test']}</td>
            <td>{failure['error']}</td>
        </tr>
"""
    html += """
    </table>
"""
    return html


def format_errors_html(report_data: Dict[str, Any]) -> str:
    """
    Format errors as HTML table.

    Args:
        report_data: Report data dictionary

    Returns:
        HTML table of errors
    """
    if report_data["errors"] == 0:
        return ""

    html = """
    <h2>Errors</h2>
    <table>
        <tr><th>Test</th><th>Error</th></tr>
"""
    for error in report_data["errors_details"]:
        html += f"""
        <tr>
            <td>{error['test']}</td>
            <td>{error['error']}</td>
        </tr>
"""
    html += """
    </table>
"""
    return html


def print_summary(report_data: Dict[str, Any], generated_files: List[str]) -> None:
    """
    Print report summary to console.

    Args:
        report_data: Report data dictionary
        generated_files: List of generated file paths
    """
    print("\n" + "=" * 80)
    print("TEST REPORT GENERATED")
    print("=" * 80)
    print(f"Tests Run: {report_data['tests_run']}")
    print(f"Passed: {report_data['passed']}")
    print(f"Failed: {report_data['failures']}")
    print(f"Errors: {report_data['errors']}")
    print(f"Skipped: {report_data['skipped']}")
    print(f"Success Rate: {report_data['success_rate']:.1f}%")
    print(f"Elapsed: {report_data['elapsed']:.2f}s")
    print("")
    print("Generated files:")
    for file_path in generated_files:
        print(f"  - {file_path}")
    print("=" * 80)
