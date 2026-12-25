#!/usr/bin/env python3
"""Validate structural and high-confidence semantic rules in Gherkin files.

The validator intentionally uses only the Python standard library. Deterministic
violations are errors; natural-language heuristics are warnings so a reviewer can
resolve possible false positives. Use ``--strict`` for an acceptance baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


ERROR = "ERROR"
WARNING = "WARNING"


@dataclass(frozen=True)
class Issue:
    """A validation finding tied to a source location."""

    path: str
    line: int
    severity: str
    code: str
    message: str


@dataclass
class Step:
    """A parsed Gherkin step."""

    keyword: str
    effective_keyword: str | None
    text: str
    line: int
    attachments: list[str] = field(default_factory=list)
    argument_kind: str | None = None


@dataclass
class ExamplesBlock:
    """One Examples table belonging to a Scenario Outline."""

    line: int
    header_line: int | None = None
    headers: list[str] = field(default_factory=list)
    rows: list[tuple[int, list[str]]] = field(default_factory=list)


@dataclass
class Scenario:
    """A Scenario or Scenario Outline."""

    kind: str
    title: str
    line: int
    steps: list[Step] = field(default_factory=list)
    examples: list[ExamplesBlock] = field(default_factory=list)


@dataclass
class FeatureDocument:
    """The supported subset of one Gherkin feature file."""

    path: Path
    feature_count: int = 0
    title: str = ""
    feature_line: int = 1
    description: list[str] = field(default_factory=list)
    background_count: int = 0
    background_line: int = 1
    background_steps: list[Step] = field(default_factory=list)
    scenarios: list[Scenario] = field(default_factory=list)


FEATURE_RE = re.compile(r"^Feature\s*:\s*(.*)$", re.IGNORECASE)
BACKGROUND_RE = re.compile(r"^Background\s*:\s*(.*)$", re.IGNORECASE)
OUTLINE_RE = re.compile(r"^Scenario\s+Outline\s*:\s*(.*)$", re.IGNORECASE)
SCENARIO_RE = re.compile(r"^Scenario\s*:\s*(.*)$", re.IGNORECASE)
EXAMPLES_RE = re.compile(r"^Examples\s*:\s*(.*)$", re.IGNORECASE)
STEP_RE = re.compile(r"^(Given|When|Then|And|But)\b\s*(.*)$", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"<([^<>]+)>")
KEBAB_FEATURE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*\.feature$")

SMALL_TITLE_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "from",
    "in",
    "nor",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}

HIGH_CONFIDENCE_INTERNAL_PATTERNS = (
    re.compile(r"\bdatabase\b.*\b(contains?|has|row|record)\b", re.IGNORECASE),
    re.compile(
        r"\b(row|record)\b.*\b(exists?|stored)\b.*\b(database|table)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bselect\s+.+\bfrom\b", re.IGNORECASE),
    re.compile(r"\bprivate\s+(method|field)\b", re.IGNORECASE),
    re.compile(r"\binternal\s+state\b", re.IGNORECASE),
    re.compile(r"\bpassword\s+hash\b", re.IGNORECASE),
    re.compile(r"(数据库|数据表).*(包含|存在).*(行|记录)"),
    re.compile(r"(行|记录).*(存在|保存|位于).*(数据库|数据表)"),
    re.compile(r"(查询|检查).*(数据库|数据表|sql)"),
    re.compile(r"(私有方法|私有字段|内部状态|密码哈希)"),
)

IMPERATIVE_UI_PATTERNS = (
    re.compile(r"\b(click|press)\b.*\b(button|link)\b", re.IGNORECASE),
    re.compile(r"\b(fill|type)\b.*\b(field|input)\b", re.IGNORECASE),
    re.compile(r"\bwait\b.*\b(page|element|dashboard).*(load|visible)", re.IGNORECASE),
    re.compile(r"\b(css|xpath|dom|selector)\b", re.IGNORECASE),
    re.compile(r"(点击|按下).*(按钮|链接)"),
    re.compile(r"(填写|填入).*(输入框|字段|表单)"),
    re.compile(r"等待.*(页面|元素|仪表盘).*(加载|出现|可见)"),
    re.compile(r"(css|xpath|dom|选择器)", re.IGNORECASE),
)

GIVEN_ASSERTION_PATTERNS = (
    re.compile(r"\b(should|assert|verify|returns?|displays?)\b", re.IGNORECASE),
    re.compile(r"(应该|应当|断言|验证|返回|显示)"),
)

POSSIBLE_INTERNAL_PATTERNS = (
    re.compile(r"\b(cache|queue|repository|internal service)\b", re.IGNORECASE),
    re.compile(r"\btable\b.*\b(row|record)\b", re.IGNORECASE),
    re.compile(r"(缓存|内部队列|内部服务|仓储层|repository)", re.IGNORECASE),
    re.compile(r"表中.*(包含|存在).*(行|记录)"),
)


class InputError(Exception):
    """Raised when CLI inputs cannot be inspected."""


def make_issue(
    document: FeatureDocument,
    line: int,
    severity: str,
    code: str,
    message: str,
) -> Issue:
    """Create a normalized issue for a document."""

    return Issue(str(document.path), max(line, 1), severity, code, message)


def parse_table_row(raw_line: str) -> list[str]:
    """Parse a simple Gherkin table row, preserving escaped pipes."""

    content = raw_line.strip()
    if not (content.startswith("|") and content.endswith("|")):
        return []
    content = content[1:-1]
    cells = re.split(r"(?<!\\)\|", content)
    return [cell.replace(r"\|", "|").strip() for cell in cells]


def parse_feature(path: Path) -> tuple[FeatureDocument, list[Issue]]:
    """Parse a feature file with a small deterministic state machine."""

    document = FeatureDocument(path=path)
    issues: list[Issue] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise InputError(f"无法读取 {path}: {exc}") from exc

    current_scenario: Scenario | None = None
    current_examples: ExamplesBlock | None = None
    current_step: Step | None = None
    in_background = False
    last_semantic: str | None = None
    executable_section_seen = False
    docstring_marker: str | None = None
    docstring_step: Step | None = None

    for line_number, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()

        if docstring_marker is not None:
            if stripped.startswith(docstring_marker):
                docstring_marker = None
                docstring_step = None
            elif docstring_step is not None:
                docstring_step.attachments.append(raw_line)
            continue

        if stripped.startswith('"""') or stripped.startswith("```"):
            if current_step is None:
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH015",
                        "DocString 必须紧随一个 Given/When/Then 步骤",
                    )
                )
                docstring_step = None
            elif current_step.argument_kind is not None:
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH015",
                        "一个步骤只能包含一个 DocString 或 DataTable 参数",
                    )
                )
                docstring_step = None
            else:
                current_step.argument_kind = "docstring"
                docstring_step = current_step
            docstring_marker = stripped[:3]
            continue

        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("@"):
            current_step = None
            continue

        feature_match = FEATURE_RE.match(stripped)
        if feature_match:
            document.feature_count += 1
            if 1 == document.feature_count:
                document.title = feature_match.group(1).strip()
                document.feature_line = line_number
            current_scenario = None
            current_examples = None
            current_step = None
            in_background = False
            last_semantic = None
            continue

        background_match = BACKGROUND_RE.match(stripped)
        if background_match:
            executable_section_seen = True
            document.background_count += 1
            document.background_line = line_number
            if 0 == document.feature_count:
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH015",
                        "Background 出现在 Feature 之前",
                    )
                )
            if document.scenarios:
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH011",
                        "Background 必须位于所有 Scenario 之前",
                    )
                )
            current_scenario = None
            current_examples = None
            current_step = None
            in_background = True
            last_semantic = None
            continue

        outline_match = OUTLINE_RE.match(stripped)
        scenario_match = SCENARIO_RE.match(stripped)
        if outline_match or scenario_match:
            executable_section_seen = True
            if 0 == document.feature_count:
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH015",
                        "Scenario 出现在 Feature 之前",
                    )
                )
            match = outline_match if outline_match is not None else scenario_match
            kind = "outline" if outline_match is not None else "scenario"
            current_scenario = Scenario(
                kind=kind, title=match.group(1).strip(), line=line_number
            )
            document.scenarios.append(current_scenario)
            current_examples = None
            current_step = None
            in_background = False
            last_semantic = None
            continue

        examples_match = EXAMPLES_RE.match(stripped)
        if examples_match:
            if current_scenario is None or "outline" != current_scenario.kind:
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH015",
                        "Examples 只能属于 Scenario Outline",
                    )
                )
                current_examples = None
                current_step = None
                continue
            current_examples = ExamplesBlock(line=line_number)
            current_scenario.examples.append(current_examples)
            current_step = None
            continue

        if stripped.startswith("|"):
            if current_examples is None:
                # Data tables attached to steps are valid and do not affect step counts.
                if current_step is None:
                    issues.append(
                        make_issue(
                            document,
                            line_number,
                            ERROR,
                            "GH015",
                            "DataTable 必须紧随一个 Given/When/Then 步骤",
                        )
                    )
                elif current_step.argument_kind not in {None, "datatable"}:
                    issues.append(
                        make_issue(
                            document,
                            line_number,
                            ERROR,
                            "GH015",
                            "一个步骤只能包含一个 DocString 或 DataTable 参数",
                        )
                    )
                else:
                    current_step.argument_kind = "datatable"
                    current_step.attachments.append(raw_line)
                continue
            cells = parse_table_row(stripped)
            if not current_examples.headers:
                current_examples.headers = cells
                current_examples.header_line = line_number
            else:
                current_examples.rows.append((line_number, cells))
            continue

        step_match = STEP_RE.match(stripped)
        if step_match:
            keyword = step_match.group(1).capitalize()
            text = step_match.group(2).strip()
            if keyword in {"And", "But"}:
                effective_keyword = last_semantic
                if effective_keyword is None:
                    issues.append(
                        make_issue(
                            document,
                            line_number,
                            ERROR,
                            "GH008",
                            f"{keyword} 没有可继承的 Given/When/Then 语义",
                        )
                    )
            else:
                effective_keyword = keyword
                last_semantic = keyword

            if not text:
                issues.append(
                    make_issue(
                        document, line_number, ERROR, "GH015", "步骤文本不能为空"
                    )
                )

            step = Step(keyword, effective_keyword, text, line_number)
            if in_background:
                document.background_steps.append(step)
                current_step = step
            elif current_scenario is not None:
                current_scenario.steps.append(step)
                current_step = step
            else:
                current_step = None
                issues.append(
                    make_issue(
                        document,
                        line_number,
                        ERROR,
                        "GH015",
                        "步骤不属于 Background 或 Scenario",
                    )
                )
            current_examples = None
            continue

        if 1 == document.feature_count and not executable_section_seen:
            current_step = None
            document.description.append(stripped)
            continue
        if (
            current_scenario is not None
            and not current_scenario.steps
            and current_examples is None
        ):
            # Gherkin permits a free-form Scenario description before its first step.
            continue
        if in_background and not document.background_steps:
            current_step = None
            continue

        current_step = None
        issues.append(
            make_issue(
                document, line_number, ERROR, "GH015", f"无法识别或归属内容: {stripped}"
            )
        )

    if docstring_marker is not None:
        issues.append(
            make_issue(document, len(lines), ERROR, "GH015", "DocString 未闭合")
        )
    return document, issues


def has_title_case(title: str) -> bool:
    """Return whether English words follow a practical Title Case convention."""

    if re.search(r"[\u3400-\u9fff]", title):
        return True
    words = re.findall(r"[A-Za-z][A-Za-z0-9'’-]*", title)
    if not words:
        return True
    for index, word in enumerate(words):
        plain = word.replace("’", "'")
        lower = plain.lower()
        if 0 < index and lower in SMALL_TITLE_WORDS:
            continue
        if plain.isupper():
            continue
        if not plain[0].isupper():
            return False
    return True


def normalized_scenario_signature(scenario: Scenario) -> tuple[str, ...]:
    """Normalize literals to find scenarios likely duplicated only for data."""

    normalized: list[str] = []
    for step in scenario.steps:
        text = re.sub(r'"[^"\n]*"', '"<value>"', step.text)
        text = re.sub(r"'[^'\n]*'", "'<value>'", text)
        text = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", text)
        text = PLACEHOLDER_RE.sub("<value>", text)
        text = re.sub(r"\s+", " ", text.strip().lower())
        normalized.append(f"{step.effective_keyword}:{text}")
    return tuple(normalized)


def check_step_language(document: FeatureDocument, step: Step) -> list[Issue]:
    """Apply deliberately conservative natural-language heuristics."""

    issues: list[Issue] = []
    if any(pattern.search(step.text) for pattern in IMPERATIVE_UI_PATTERNS):
        issues.append(
            make_issue(
                document,
                step.line,
                WARNING,
                "GW008",
                "步骤疑似包含命令式 UI 操作，应改为声明业务意图",
            )
        )

    if "Given" == step.effective_keyword and any(
        pattern.search(step.text) for pattern in GIVEN_ASSERTION_PATTERNS
    ):
        issues.append(
            make_issue(
                document,
                step.line,
                WARNING,
                "GW007",
                "Given 疑似包含断言；Given 应只描述前置状态",
            )
        )

    if "Then" == step.effective_keyword:
        if any(
            pattern.search(step.text) for pattern in HIGH_CONFIDENCE_INTERNAL_PATTERNS
        ):
            issues.append(
                make_issue(
                    document,
                    step.line,
                    ERROR,
                    "GH014",
                    "Then 断言了数据库、私有成员或内部状态，违反黑盒边界",
                )
            )
        elif any(pattern.search(step.text) for pattern in POSSIBLE_INTERNAL_PATTERNS):
            issues.append(
                make_issue(
                    document,
                    step.line,
                    WARNING,
                    "GW009",
                    "Then 可能依赖内部实现，请确认结果能从公开边界观察",
                )
            )
    return issues


def check_outline(document: FeatureDocument, scenario: Scenario) -> list[Issue]:
    """Validate Examples tables and placeholder coverage."""

    issues: list[Issue] = []
    placeholders = set(PLACEHOLDER_RE.findall(scenario.title))
    for step in scenario.steps:
        placeholders.update(PLACEHOLDER_RE.findall(step.text))
        for attachment in step.attachments:
            placeholders.update(PLACEHOLDER_RE.findall(attachment))

    if not scenario.examples:
        issues.append(
            make_issue(
                document,
                scenario.line,
                ERROR,
                "GH012",
                "Scenario Outline 缺少 Examples",
            )
        )
        return issues

    for block in scenario.examples:
        if not block.headers or block.header_line is None:
            issues.append(
                make_issue(document, block.line, ERROR, "GH012", "Examples 缺少表头")
            )
            continue
        if any(not header for header in block.headers) or len(
            set(block.headers)
        ) != len(block.headers):
            issues.append(
                make_issue(
                    document,
                    block.header_line,
                    ERROR,
                    "GH012",
                    "Examples 表头包含空列或重复列",
                )
            )
        if not block.rows:
            issues.append(
                make_issue(
                    document, block.line, ERROR, "GH012", "Examples 至少需要一行数据"
                )
            )
        for row_line, cells in block.rows:
            if len(cells) != len(block.headers):
                issues.append(
                    make_issue(
                        document,
                        row_line,
                        ERROR,
                        "GH012",
                        f"Examples 数据列数 {len(cells)} 与表头列数 {len(block.headers)} 不一致",
                    )
                )
        missing = placeholders - set(block.headers)
        if missing:
            issues.append(
                make_issue(
                    document,
                    block.header_line,
                    ERROR,
                    "GH013",
                    f"Examples 未定义占位符: {', '.join(sorted(missing))}",
                )
            )
        unused = set(block.headers) - placeholders
        if unused:
            issues.append(
                make_issue(
                    document,
                    block.header_line,
                    WARNING,
                    "GW011",
                    f"Examples 包含未使用列: {', '.join(sorted(unused))}",
                )
            )
    return issues


def validate_document(
    document: FeatureDocument, parse_issues: Sequence[Issue]
) -> list[Issue]:
    """Validate one parsed feature document."""

    issues = list(parse_issues)
    if not KEBAB_FEATURE_RE.fullmatch(document.path.name):
        issues.append(
            make_issue(
                document,
                1,
                ERROR,
                "GH001",
                "Feature 文件名必须为小写短横线格式，例如 password-reset.feature",
            )
        )

    if 1 != document.feature_count:
        issues.append(
            make_issue(
                document,
                document.feature_line,
                ERROR,
                "GH002",
                f"每个文件必须且只能包含一个 Feature，当前为 {document.feature_count}",
            )
        )
    if 1 <= document.feature_count and not document.title:
        issues.append(
            make_issue(
                document, document.feature_line, ERROR, "GH002", "Feature 标题不能为空"
            )
        )
    if 1 == document.feature_count and not document.description:
        issues.append(
            make_issue(
                document,
                document.feature_line,
                ERROR,
                "GH003",
                "Feature 标题下必须说明业务价值",
            )
        )

    scenario_count = len(document.scenarios)
    if 0 == scenario_count:
        issues.append(
            make_issue(
                document,
                document.feature_line,
                ERROR,
                "GH005",
                "Feature 至少需要一个 Scenario",
            )
        )
    elif scenario_count < 3:
        issues.append(
            make_issue(
                document,
                document.feature_line,
                WARNING,
                "GW001",
                f"Feature 只有 {scenario_count} 个场景；请复核是否遗漏拒绝或边界行为",
            )
        )
    elif scenario_count > 8:
        issues.append(
            make_issue(
                document,
                document.feature_line,
                ERROR,
                "GH005",
                f"Feature 有 {scenario_count} 个场景，超过 8 个时必须按能力拆分",
            )
        )

    if document.background_count > 1:
        issues.append(
            make_issue(
                document,
                document.background_line,
                ERROR,
                "GH011",
                f"一个 Feature 只能有一个 Background，当前为 {document.background_count}",
            )
        )
    if document.background_count and not document.background_steps:
        issues.append(
            make_issue(
                document,
                document.background_line,
                ERROR,
                "GH011",
                "Background 至少需要一个 Given 前置条件",
            )
        )
    if document.background_count and scenario_count < 2:
        issues.append(
            make_issue(
                document,
                document.background_line,
                WARNING,
                "GW010",
                "Background 未被至少两个场景共享，应移回 Scenario",
            )
        )
    for step in document.background_steps:
        if step.effective_keyword not in {"Given", None}:
            issues.append(
                make_issue(
                    document,
                    step.line,
                    ERROR,
                    "GH011",
                    "Background 只能包含 Given 语义的前置条件",
                )
            )
        issues.extend(check_step_language(document, step))

    if document.title and not has_title_case(document.title):
        issues.append(
            make_issue(
                document,
                document.feature_line,
                WARNING,
                "GW002",
                "英文 Feature 标题应使用 Title Case",
            )
        )
    if document.path.stem in {"everything", "all-features", "system-test", "all"}:
        issues.append(
            make_issue(
                document, 1, WARNING, "GW003", "文件名过于宽泛，应按业务能力拆分"
            )
        )
    if re.search(
        r"(^|\b)(test|testing|verify)\b|测试|验证.*(接口|方法|controller)",
        document.title,
        re.IGNORECASE,
    ):
        issues.append(
            make_issue(
                document,
                document.feature_line,
                WARNING,
                "GW004",
                "Feature 标题疑似描述测试或实现，而不是业务能力",
            )
        )

    seen_titles: dict[str, int] = {}
    seen_signatures: dict[tuple[str, ...], Scenario] = {}
    background_given = any(
        "Given" == step.effective_keyword for step in document.background_steps
    )
    for scenario in document.scenarios:
        if not scenario.title:
            issues.append(
                make_issue(
                    document, scenario.line, ERROR, "GH004", "Scenario 标题不能为空"
                )
            )
        normalized_title = re.sub(r"\s+", " ", scenario.title.strip().casefold())
        if normalized_title in seen_titles:
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    ERROR,
                    "GH004",
                    f"Scenario 标题重复，首次出现于第 {seen_titles[normalized_title]} 行",
                )
            )
        else:
            seen_titles[normalized_title] = scenario.line

        if scenario.title and not has_title_case(scenario.title):
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    WARNING,
                    "GW002",
                    "英文 Scenario 标题应使用 Title Case",
                )
            )
        if re.search(
            r"(^|\b)(test|testing|verify)\b|测试|验证.*(接口|方法|controller)",
            scenario.title,
            re.IGNORECASE,
        ):
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    WARNING,
                    "GW004",
                    "Scenario 标题疑似描述测试动作或实现细节，而不是可感知结果",
                )
            )

        step_count = len(scenario.steps)
        expanded_count = step_count + len(document.background_steps)
        if expanded_count < 3:
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    WARNING,
                    "GW005",
                    f"合并 Background 后场景只有 {expanded_count} 个步骤；"
                    "请确认前置、动作和结果均完整",
                )
            )
        if step_count > 7:
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    ERROR,
                    "GH009",
                    f"场景有 {step_count} 个步骤，超过 7 个时应拆分",
                )
            )
        if expanded_count > 7:
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    WARNING,
                    "GW006",
                    f"合并 Background 后场景有 {expanded_count} 个执行步骤",
                )
            )

        raw_when_count = sum(1 for step in scenario.steps if "When" == step.keyword)
        if 1 != raw_when_count:
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    ERROR,
                    "GH006",
                    f"每个场景必须且只能有一个核心 When，当前为 {raw_when_count}",
                )
            )
        if not any("Then" == step.effective_keyword for step in scenario.steps):
            issues.append(
                make_issue(
                    document, scenario.line, ERROR, "GH007", "场景缺少 Then 可观测结果"
                )
            )
        if not background_given and not any(
            "Given" == step.effective_keyword for step in scenario.steps
        ):
            issues.append(
                make_issue(
                    document, scenario.line, ERROR, "GH010", "场景缺少 Given 前置条件"
                )
            )

        highest_rank = 0
        ranks = {"Given": 1, "When": 2, "Then": 3}
        for step in scenario.steps:
            issues.extend(check_step_language(document, step))
            rank = ranks.get(step.effective_keyword or "", 0)
            if rank and rank < highest_rank:
                issues.append(
                    make_issue(
                        document,
                        step.line,
                        ERROR,
                        "GH008",
                        "步骤语义顺序非法，应按 Given → When → Then 排列",
                    )
                )
            highest_rank = max(highest_rank, rank)

        if "outline" == scenario.kind:
            issues.extend(check_outline(document, scenario))
        elif scenario.examples:
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    ERROR,
                    "GH015",
                    "普通 Scenario 不能包含 Examples",
                )
            )

        signature = normalized_scenario_signature(scenario)
        if signature and signature in seen_signatures:
            prior = seen_signatures[signature]
            issues.append(
                make_issue(
                    document,
                    scenario.line,
                    WARNING,
                    "GW012",
                    f"场景与第 {prior.line} 行仅数据疑似不同，考虑使用 Scenario Outline",
                )
            )
        else:
            seen_signatures[signature] = scenario

    return sorted(
        set(issues),
        key=lambda item: (
            item.path,
            item.line,
            0 if ERROR == item.severity else 1,
            item.code,
            item.message,
        ),
    )


def resolve_feature_paths(raw_paths: Iterable[str]) -> list[Path]:
    """Resolve files and recursively scan directories without duplicates."""

    resolved: dict[Path, None] = {}
    for raw_path in raw_paths:
        path = Path(raw_path).expanduser()
        if not path.exists():
            raise InputError(f"路径不存在: {path}")
        if path.is_dir():
            for candidate in sorted(path.rglob("*.feature")):
                if candidate.is_file():
                    resolved[candidate.resolve()] = None
        elif path.is_file() and ".feature" == path.suffix:
            resolved[path.resolve()] = None
        else:
            raise InputError(f"不是 .feature 文件或目录: {path}")
    if not resolved:
        raise InputError("输入路径中没有找到 .feature 文件")
    return list(resolved.keys())


def lint_paths(raw_paths: Iterable[str]) -> tuple[list[Path], list[Issue]]:
    """Resolve and validate all requested feature files."""

    feature_paths = resolve_feature_paths(raw_paths)
    all_issues: list[Issue] = []
    for path in feature_paths:
        document, parse_issues = parse_feature(path)
        all_issues.extend(validate_document(document, parse_issues))
    return feature_paths, sorted(
        all_issues,
        key=lambda item: (
            item.path,
            item.line,
            0 if ERROR == item.severity else 1,
            item.code,
        ),
    )


def print_text(feature_paths: Sequence[Path], issues: Sequence[Issue]) -> None:
    """Print human-readable findings and a compact summary."""

    for issue in issues:
        print(
            f"{issue.path}:{issue.line}: {issue.severity} {issue.code} {issue.message}"
        )
    error_count = sum(1 for issue in issues if ERROR == issue.severity)
    warning_count = sum(1 for issue in issues if WARNING == issue.severity)
    print(
        f"Checked {len(feature_paths)} feature file(s): "
        f"{error_count} error(s), {warning_count} warning(s)."
    )


def print_json(feature_paths: Sequence[Path], issues: Sequence[Issue]) -> None:
    """Print stable machine-readable JSON output."""

    error_count = sum(1 for issue in issues if ERROR == issue.severity)
    warning_count = sum(1 for issue in issues if WARNING == issue.severity)
    payload = {
        "files": [str(path) for path in feature_paths],
        "summary": {
            "files": len(feature_paths),
            "errors": error_count,
            "warnings": warning_count,
        },
        "issues": [asdict(issue) for issue in issues],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""

    parser = argparse.ArgumentParser(
        description="校验 Gherkin Feature 的结构、黑盒边界和常见反模式。"
    )
    parser.add_argument("paths", nargs="+", help=".feature 文件或递归扫描目录")
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="输出格式，默认 text",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="把语义启发式 WARNING 也作为失败处理",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the validator and return its documented process exit code."""

    args = build_parser().parse_args(argv)
    try:
        feature_paths, issues = lint_paths(args.paths)
    except InputError as exc:
        if "json" == args.format:
            print(json.dumps({"input_error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    if "json" == args.format:
        print_json(feature_paths, issues)
    else:
        print_text(feature_paths, issues)

    has_errors = any(ERROR == issue.severity for issue in issues)
    has_warnings = any(WARNING == issue.severity for issue in issues)
    return 1 if has_errors or (args.strict and has_warnings) else 0


if __name__ == "__main__":
    sys.exit(main())
