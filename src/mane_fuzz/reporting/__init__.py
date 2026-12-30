"""Reporting, interactive HTML Failure Map, pytest cassette export, and CI diffing."""

from mane_fuzz.reporting.ci_diff import (
    ArchiveDiff,
    diff_archives,
    render_diff_ascii,
    render_diff_markdown,
)
from mane_fuzz.reporting.github_issues import (
    BugIssue,
    extract_deduplicated_issues,
    render_bug_report_markdown,
    submit_github_issues,
    write_bug_report_markdown,
)
from mane_fuzz.reporting.html_map import render_html_failure_map, write_html_failure_map
from mane_fuzz.reporting.pytest_export import export_cassettes, export_pytest_suite

__all__ = [
    "ArchiveDiff",
    "BugIssue",
    "diff_archives",
    "export_cassettes",
    "export_pytest_suite",
    "extract_deduplicated_issues",
    "render_bug_report_markdown",
    "render_diff_ascii",
    "render_diff_markdown",
    "render_html_failure_map",
    "submit_github_issues",
    "write_bug_report_markdown",
    "write_html_failure_map",
]
