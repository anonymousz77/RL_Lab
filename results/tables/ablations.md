| Variant                         | Envs    |   Seeds | Final success, sampled (IQM [95% CI])   |   LLM requests / 1k steps |   Backend calls / 1k steps |   Wall-clock / run (min) |
|:--------------------------------|:--------|--------:|:----------------------------------------|--------------------------:|---------------------------:|-------------------------:|
| teacher_llm-cache-off           | colored |       5 | 0.11 [0.07, 0.18]                       |                     0.072 |                      0.072 |                      6.6 |
| teacher_llm-qwen-1.5b           | colored |       5 | 0.34 [0.24, 0.41]                       |                     0.072 |                      0.014 |                      5.6 |
| teacher_llm-qwen-3b             | colored |       5 | 0.29 [0.25, 0.34]                       |                     0.072 |                      0.014 |                      5.6 |
| teacher_llm-sched-adaptive      | colored |       5 | 0.08 [0.05, 0.15]                       |                     0.072 |                      0     |                      4.9 |
| teacher_llm-sched-constant      | colored |       5 | 0.13 [0.10, 0.16]                       |                     0.072 |                      0     |                      5.4 |
| teacher_llm-sched-exponential   | colored |       5 | 0.05 [0.02, 0.08]                       |                     0.072 |                      0     |                      4.8 |
| teacher_llm_reflexion-memory-1  | colored |       5 | 0.11 [0.03, 0.19]                       |                     3.342 |                      3.049 |                     67.1 |
| teacher_llm_reflexion-memory-8  | colored |       5 | 0.08 [0.04, 0.12]                       |                     1.238 |                      0.88  |                     22.7 |
| teacher_llm_reflexion-qwen-1.5b | colored |       5 | 0.19 [0.07, 0.27]                       |                     0.331 |                      0.239 |                      8.5 |
| teacher_llm_reflexion-qwen-3b   | colored |       5 | 0.35 [0.32, 0.40]                       |                     0.67  |                      0.584 |                     15   |
