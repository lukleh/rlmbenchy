# The RLM loop and the paper

The loop is `RLM.forward()` in `rlmbenchy/rlm/rlm.py`. This file records where
it differs from the [paper](https://arxiv.org/abs/2512.24601v2), and why.

| Paper | Here | Why |
|---|---|---|
| The model sees `Metadata(stdout)`: a short prefix and the length | It sees the output itself, up to 10,000 characters per step | Simpler to debug and to measure what the model saw. The paper does not define the metadata format. |
| Code writes `state[Final]` and the loop polls it | `SUBMIT(...)` raises `FinalOutput` | Idiomatic Python, same behaviour. |
| Algorithm 1 loads `sub_RLM_M`: code can start another RLM | Only `llm_query()`, a plain LM call | The paper contradicts itself: its experiments (sections 3.2 and 4) stop at recursion depth 1. We follow the experiments. |
| No fallback without a final answer | An extract call answers from the history at the iteration limit | Partial answers can be graded. It is a failure mode to measure, not part of the algorithm. |

## Inputs are not shown in the prompt

The action prompt lists the task inputs by name, type, description and length;
the values are only in the REPL. DSPy's own RLM also shows a preview of each
value, which is left out here on purpose. If answer quality regresses, compare
against bounded previews.

What the code prints goes into every later prompt. The cap is per step, so
repeated large prints still add up, about 10,000 characters each. Keep large
values in variables and print sizes, keys and short samples.
