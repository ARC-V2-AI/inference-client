from __future__ import annotations

import pytest

from arc_v2_inference_client.python_tools import PythonToolProgram


def test_program_parser_extracts_one_python_block_after_model_preamble():
    response = (
        "👋 Sure, I can help.\n\n"
        "```python\n"
        "tools.write_file(path='index.html', content='<h1>Hello</h1>')\n"
        "```\n"
        "I will now check it."
    )

    program = PythonToolProgram.from_text(response)

    assert program.source == "tools.write_file(path='index.html', content='<h1>Hello</h1>')"


def test_program_parser_accepts_bare_valid_python():
    program = PythonToolProgram.from_text("pass")
    assert program.source == "pass"


def test_program_parser_rejects_plain_prose_for_native_fallback():
    with pytest.raises(ValueError, match="prose"):
        PythonToolProgram.from_text("👋 Hi! How can I help you today?")


def test_program_parser_rejects_multiple_python_blocks():
    response = "```python\npass\n```\n```py\npass\n```"
    with pytest.raises(ValueError, match="multiple"):
        PythonToolProgram.from_text(response)
