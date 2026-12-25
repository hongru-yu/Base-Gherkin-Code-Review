"""Behavior tests for the Gherkin quality gate."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "validate_gherkin.py"
sys.path.insert(0, str(SCRIPT_PATH.parent))

import validate_gherkin  # noqa: E402


VALID_FEATURE = """\
Feature: Password Reset
  用户可以通过注册邮箱安全地重置遗忘的密码

  Scenario: 密码重置成功
    Given 一名注册邮箱为 "alice@example.com" 的用户
    When 该用户发起密码重置请求
    Then 一封重置链接邮件发送至 "alice@example.com"

  Scenario: 未知邮箱不泄露账户信息
    Given 不存在注册邮箱为 "unknown@example.com" 的用户
    When 对该邮箱发起密码重置请求
    Then 请求方看不到该邮箱是否已注册

  Scenario: 过期链接不可用于重置密码
    Given 用户拥有一条已过期的密码重置链接
    When 用户使用该链接重置密码
    Then 用户看到链接已经失效
"""


VALID_BACKGROUND_FEATURE = """\
Feature: Shopping Cart
  顾客可以维护准备购买的商品

  Background:
    Given 一名拥有有效账号的顾客
    And 商品目录已加载

  Scenario: 商品成功加入购物车
    When 顾客将 "Widget" 加入购物车
    Then 购物车内有 1 件商品

  Scenario: 商品成功移出购物车
    Given 顾客购物车中已有 "Widget"
    When 顾客移除 "Widget"
    Then 购物车为空

  Scenario: 购物车内容可被查看
    When 顾客查看购物车
    Then 顾客看到当前购物车为空
"""


class ValidatorTest(unittest.TestCase):
    """Cover success, structural errors, heuristics and CLI contracts."""

    def write_feature(self, directory: Path, name: str, content: str) -> Path:
        """Write one isolated test feature."""

        path = directory / name
        path.write_text(content, encoding="utf-8")
        return path

    def issue_codes(self, path: Path) -> list[str]:
        """Return all issue codes for one feature."""

        _, issues = validate_gherkin.lint_paths([str(path)])
        return [issue.code for issue in issues]

    def test_valid_feature_has_no_findings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", VALID_FEATURE
            )
            self.assertEqual([], self.issue_codes(path))

    def test_background_supplies_given_without_minimum_step_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory),
                "shopping-cart.feature",
                VALID_BACKGROUND_FEATURE,
            )
            self.assertEqual([], self.issue_codes(path))

    def test_background_rejects_action_steps(self) -> None:
        content = VALID_BACKGROUND_FEATURE.replace(
            "    And 商品目录已加载",
            "    When 商品目录加载完成",
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "shopping-cart.feature", content
            )
            self.assertIn("GH011", self.issue_codes(path))

    def test_empty_background_is_an_error(self) -> None:
        content = VALID_BACKGROUND_FEATURE.replace(
            "  Background:\n"
            "    Given 一名拥有有效账号的顾客\n"
            "    And 商品目录已加载\n",
            "  Background:\n",
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "shopping-cart.feature", content
            )
            self.assertIn("GH011", self.issue_codes(path))

    def test_invalid_filename_and_multiple_when_are_errors(self) -> None:
        content = VALID_FEATURE.replace(
            '    Then 一封重置链接邮件发送至 "alice@example.com"',
            "    When 用户再次发起密码重置请求\n"
            '    Then 一封重置链接邮件发送至 "alice@example.com"',
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "Password_Reset.feature", content
            )
            codes = self.issue_codes(path)
            self.assertIn("GH001", codes)
            self.assertIn("GH006", codes)

    def test_missing_required_step_phases_are_errors(self) -> None:
        variants = (
            (
                VALID_FEATURE.replace(
                    '    Given 一名注册邮箱为 "alice@example.com" 的用户\n',
                    "",
                    1,
                ),
                "GH010",
            ),
            (
                VALID_FEATURE.replace(
                    "    When 该用户发起密码重置请求\n",
                    "",
                    1,
                ),
                "GH006",
            ),
            (
                VALID_FEATURE.replace(
                    '    Then 一封重置链接邮件发送至 "alice@example.com"\n',
                    "",
                    1,
                ),
                "GH007",
            ),
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            directory = Path(temp_directory)
            for index, (content, expected_code) in enumerate(variants, start=1):
                with self.subTest(expected_code=expected_code):
                    path = self.write_feature(
                        directory,
                        f"missing-phase-{index}.feature",
                        content,
                    )
                    self.assertIn(expected_code, self.issue_codes(path))

    def test_then_followed_by_when_is_an_order_error(self) -> None:
        content = VALID_FEATURE.replace(
            "    When 该用户发起密码重置请求\n"
            '    Then 一封重置链接邮件发送至 "alice@example.com"',
            '    Then 一封重置链接邮件发送至 "alice@example.com"\n'
            "    When 该用户发起密码重置请求",
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            self.assertIn("GH008", self.issue_codes(path))

    def test_internal_database_assertion_is_an_error(self) -> None:
        content = VALID_FEATURE.replace(
            "    Then 请求方看不到该邮箱是否已注册",
            "    Then 数据库包含一行该邮箱记录",
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            self.assertIn("GH014", self.issue_codes(path))

    def test_ambiguous_named_table_assertion_is_a_warning(self) -> None:
        content = VALID_FEATURE.replace(
            "    Then 请求方看不到该邮箱是否已注册",
            '    Then users 表中存在邮箱为 "unknown@example.com" 的记录',
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            self.assertIn("GW009", self.issue_codes(path))

    def test_mixed_chinese_title_skips_english_title_case_rule(self) -> None:
        content = VALID_FEATURE.replace(
            "Feature: Password Reset",
            "Feature: alice 密码重置",
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            self.assertNotIn("GW002", self.issue_codes(path))

    def test_outline_validates_placeholders_and_examples(self) -> None:
        content = """\
Feature: Shipping Cost
  顾客可以在结算前看到适用运费

  Scenario Outline: 按地区计算运费
    Given 包裹重量为 <weight> 千克
    When 包裹发往 <region>
    Then 运费为 <cost>

    Examples:
      | weight | region   | cost   |
      | 1      | domestic | $5.00  |
      | 5      | europe   | $20.00 |
"""
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "shipping-cost.feature", content
            )
            codes = self.issue_codes(path)
            self.assertNotIn("GH012", codes)
            self.assertNotIn("GH013", codes)
            self.assertIn("GW001", codes)

    def test_missing_outline_column_is_an_error(self) -> None:
        content = """\
Feature: Shipping Cost
  顾客可以在结算前看到适用运费

  Scenario Outline: 按地区计算运费
    Given 包裹重量为 <weight> 千克
    When 包裹发往 <region>
    Then 运费为 <cost>

    Examples:
      | weight | region |
      | 1      | europe |
"""
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "shipping-cost.feature", content
            )
            self.assertIn("GH013", self.issue_codes(path))

    def test_outline_docstring_placeholder_must_exist_in_examples(self) -> None:
        content = '''\
Feature: Shipping Quote
  顾客可以通过结构化请求获得运费报价

  Scenario Outline: 结构化请求获得运费
    Given 报价请求内容如下
      """
      {"region": "<region>"}
      """
    When 顾客请求运费报价
    Then 运费为 <cost>

    Examples:
      | cost   |
      | $15.00 |
'''
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "shipping-quote.feature", content
            )
            self.assertIn("GH013", self.issue_codes(path))

    def test_orphan_datatable_and_docstring_are_errors(self) -> None:
        orphan_table = VALID_FEATURE.replace(
            '    Given 一名注册邮箱为 "alice@example.com" 的用户',
            "    | email | alice@example.com |\n"
            '    Given 一名注册邮箱为 "alice@example.com" 的用户',
            1,
        )
        orphan_docstring = VALID_FEATURE.replace(
            '    Given 一名注册邮箱为 "alice@example.com" 的用户',
            '    """\n'
            '    {"email": "alice@example.com"}\n'
            '    """\n'
            '    Given 一名注册邮箱为 "alice@example.com" 的用户',
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            directory = Path(temp_directory)
            table_path = self.write_feature(
                directory, "orphan-table.feature", orphan_table
            )
            docstring_path = self.write_feature(
                directory, "orphan-docstring.feature", orphan_docstring
            )
            self.assertIn("GH015", self.issue_codes(table_path))
            self.assertIn("GH015", self.issue_codes(docstring_path))

    def test_step_cannot_have_multiple_argument_attachments(self) -> None:
        docstring_then_table = VALID_FEATURE.replace(
            '    Given 一名注册邮箱为 "alice@example.com" 的用户',
            '    Given 一名注册邮箱为 "alice@example.com" 的用户\n'
            '      """\n'
            '      {"email": "alice@example.com"}\n'
            '      """\n'
            "      | email | alice@example.com |",
            1,
        )
        two_docstrings = VALID_FEATURE.replace(
            '    Given 一名注册邮箱为 "alice@example.com" 的用户',
            '    Given 一名注册邮箱为 "alice@example.com" 的用户\n'
            '      """\n'
            "      first\n"
            '      """\n'
            '      """\n'
            "      second\n"
            '      """',
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            directory = Path(temp_directory)
            first_path = self.write_feature(
                directory, "docstring-then-table.feature", docstring_then_table
            )
            second_path = self.write_feature(
                directory, "two-docstrings.feature", two_docstrings
            )
            self.assertIn("GH015", self.issue_codes(first_path))
            self.assertIn("GH015", self.issue_codes(second_path))

    def test_imperative_ui_language_is_a_warning(self) -> None:
        content = VALID_FEATURE.replace(
            "    When 该用户发起密码重置请求",
            '    When 用户点击 "重置密码" 按钮',
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            self.assertIn("GW008", self.issue_codes(path))

    def test_strict_mode_fails_on_warning_and_json_is_machine_readable(self) -> None:
        content = VALID_FEATURE.replace(
            "    When 该用户发起密码重置请求",
            '    When 用户点击 "重置密码" 按钮',
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    str(path),
                    "--strict",
                    "--format",
                    "json",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(1, result.returncode)
            payload = json.loads(result.stdout)
            self.assertEqual(0, payload["summary"]["errors"])
            self.assertGreaterEqual(payload["summary"]["warnings"], 1)

    def test_default_mode_allows_warning(self) -> None:
        content = VALID_FEATURE.replace(
            "    When 该用户发起密码重置请求",
            '    When 用户点击 "重置密码" 按钮',
            1,
        )
        with tempfile.TemporaryDirectory() as temp_directory:
            path = self.write_feature(
                Path(temp_directory), "password-reset.feature", content
            )
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(path)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, result.returncode)
            self.assertIn("GW008", result.stdout)

    def test_missing_input_returns_exit_code_two(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "/definitely/not/a/feature"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(2, result.returncode)
        self.assertIn("INPUT ERROR", result.stderr)


if __name__ == "__main__":
    unittest.main()
