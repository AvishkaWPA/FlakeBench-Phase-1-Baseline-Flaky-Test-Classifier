# ---------------------------------------------------------------------------
# Zero-shot prompt (baseline)
# ---------------------------------------------------------------------------

def zero_shot(test_code: str) -> str:
    """Return a zero-shot classification prompt."""
    return f"""You are a software testing expert.

Determine whether the following Java test is flaky.

A flaky test behaves inconsistently across runs without any code changes. Common causes include:
- Concurrency / race conditions
- Time-dependent assertions (sleep, timeouts)
- Order-dependent test state
- Asynchronous operations with unreliable waits
- Non-deterministic data structures (unordered collections)

Respond ONLY with one of these two tokens on a single line:
FLAKY
NON_FLAKY

Test Code:
{test_code}
"""


# ---------------------------------------------------------------------------
# Few-shot prompt (adds two labelled examples)
# ---------------------------------------------------------------------------

_FEW_SHOT_EXAMPLES = """
--- EXAMPLE 1 (FLAKY) ---
@Test
public void testRenewToken() throws Exception {
    for (int i = 0; i < 60; i++) {
        Thread.sleep(500);
        if (token.renewCount > 0) break;
    }
    assertTrue(token.renewCount > 0);
}
Label: FLAKY
Reason: Uses Thread.sleep in a polling loop — timing-dependent.

--- EXAMPLE 2 (NON_FLAKY) ---
@Test
public void testAdd() {
    Calculator calc = new Calculator();
    int result = calc.add(2, 3);
    assertEquals(5, result);
}
Label: NON_FLAKY
Reason: Pure deterministic computation with no external state.
"""


def few_shot(test_code: str) -> str:
    """Return a few-shot classification prompt with two labelled examples."""
    return f"""You are a software testing expert.

Determine whether the following Java test is flaky.

A flaky test behaves inconsistently across runs without any code changes. Common causes include:
- Concurrency / race conditions
- Time-dependent assertions (sleep, timeouts)
- Order-dependent test state
- Asynchronous operations with unreliable waits
- Non-deterministic data structures (unordered collections)

Here are two examples:
{_FEW_SHOT_EXAMPLES}
---

Now classify this test.

Respond ONLY with one of these two tokens on a single line:
FLAKY
NON_FLAKY

Test Code:
{test_code}
"""


# ---------------------------------------------------------------------------
# Chain-of-Thought prompt
# ---------------------------------------------------------------------------

def chain_of_thought(test_code: str) -> str:
    """Return a CoT prompt asking the model to reason step-by-step."""
    return f"""You are a software testing expert.

Analyze the following Java test and determine if it is flaky.

A flaky test behaves inconsistently across runs without any code changes. Common causes include:
- Concurrency / race conditions
- Time-dependent assertions (sleep, timeouts)
- Order-dependent test state
- Asynchronous operations with unreliable waits
- Non-deterministic data structures (unordered collections)

Think step by step:
1. Identify any time-sensitive operations (Thread.sleep, System.currentTimeMillis, etc.)
2. Identify any concurrency constructs (Thread, ExecutorService, synchronized, etc.)
3. Identify any async waits or polling loops
4. Identify any order-dependent or shared mutable state
5. Based on the above, decide if the test is flaky

After your reasoning, output your final answer on the LAST line as EXACTLY one of:
FLAKY
NON_FLAKY

Test Code:
{test_code}
"""


# ---------------------------------------------------------------------------
# Registry — easy lookup by name
# ---------------------------------------------------------------------------

PROMPT_STRATEGIES = {
    "zero_shot": zero_shot,
    "few_shot": few_shot,
    "cot": chain_of_thought,
}


def create_prompt(test_code: str, strategy: str = "zero_shot") -> str:
    """
    Build a classification prompt.

    Parameters
    ----------
    test_code : str
        Raw Java test source code.
    strategy : str
        One of 'zero_shot', 'few_shot', 'cot'.  Defaults to 'zero_shot'.

    Returns
    -------
    str
        Formatted prompt string ready to send to the LLM.
    """
    if strategy not in PROMPT_STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Choose from: {list(PROMPT_STRATEGIES.keys())}"
        )
    return PROMPT_STRATEGIES[strategy](test_code)
