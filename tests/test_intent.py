"""What a prompt says about memory itself."""

import pytest

from kanerva.intent import corrects, wants_fresh, wants_pause, wants_resume


@pytest.mark.parametrize("prompt", [
    "Do a fresh research report on vector databases. Don't use memory for this.",
    "do not use your memory here",
    "Research this without memory.",
    "ignore memory and start over",
    "ignore the notes from earlier sessions",
    "take nothing from memory",
    "do not take any dates from memory",
    "turn off memory for this session",
    "kanerva off",
    "Kanerva: off",
    "disable the memory plugin",
    "no memory please",
    "Start a research session on vector databases. Use everything clean.",
])
def test_a_prompt_that_names_memory_can_ask_for_a_session_without_it(prompt):
    assert wants_pause(prompt)


@pytest.mark.parametrize("prompt", [
    "don't use memory-mapped files for the index",
    "do not use memory pools here",
    "fix the leak without increasing memory usage",
    "make it work without memory leaks",
    "ignore memory errors in valgrind output",
    "turn off memory profiling in CI",
    "disable memory protection for the test",
    "there is no memory left on the device",
    "what do you have in memory about the parser?",
    "search memory for the release steps",
    "create a clean session for each test",
    "use only clean data for training",
    "keep everything clean and tidy",
])
def test_memory_as_a_machine_has_it_is_no_request(prompt):
    assert not wants_pause(prompt)


@pytest.mark.parametrize("prompt", [
    "let's start from scratch", "I want a clean slate for this", "do the comparison again with fresh eyes",
    "research it again without the old results", "open a clean session for this",
])
def test_words_for_a_fresh_start_that_name_no_memory_are_left_to_the_agent(prompt):
    assert wants_fresh(prompt) and not wants_pause(prompt)


@pytest.mark.parametrize("prompt", [
    "how do I run the tests?", "run a clean build", "do a fresh install of the dependencies", "the tests need a fresh database for each run",
    "git clean -fdx and rebuild",
])
def test_a_clean_build_is_no_fresh_start(prompt):
    assert not wants_fresh(prompt)


@pytest.mark.parametrize("prompt", ["kanerva on", "turn memory back on", "use memory again"])
def test_a_prompt_can_bring_memory_back(prompt):
    assert wants_resume(prompt)


@pytest.mark.parametrize("prompt", ["don't use memory again", "use memory-mapped files", "how do I run the tests?"])
def test_a_repeated_refusal_brings_nothing_back(prompt):
    assert not wants_resume(prompt)


def test_a_long_prompt_is_read_at_its_ends():
    pasted = "Why does this fail?\n" + "a line of a build log\n" * 500 + "do not use memory.\n" + "a line of a build log\n" * 500 + "Explain the first error."
    assert not wants_pause(pasted)
    assert wants_pause(pasted + " And do not use memory for this.")


@pytest.mark.parametrize("prompt", [
    "that's wrong", "This is not right.", "it's outdated", "you're wrong about the date", "the date is wrong",
    "wrong date, today is December 12", "you got the version wrong", "No, it is 2026-12-12",
    "the data is wrong", "you put wrong data from memory into the report",
])
def test_a_prompt_can_say_that_something_was_wrong(prompt):
    assert corrects(prompt)


@pytest.mark.parametrize("prompt", [
    "how do I run the tests?", "add a test for the date parser", "upgrade the old version of numpy",
    "implement error handling for wrong input", "this is the right approach, continue",
])
def test_a_task_is_no_correction(prompt):
    assert not corrects(prompt)


def test_a_complaint_deep_in_pasted_text_is_not_the_users():
    pasted = "Why does this fail?\n" + "a line of a build log\n" * 500 + "this is wrong.\n" + "a line of a build log\n" * 500 + "Explain the first error."
    assert not corrects(pasted)
    assert corrects(pasted + " No, that's wrong.")
