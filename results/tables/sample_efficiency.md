| Method                  | Threshold   | SimpleDoorKey 5-10   | LavaDoorKey 5-10   | ColoredDoorKey 5-10   | DoorKey 8x8       | DoorKey 12-14     |
|:------------------------|:------------|:---------------------|:-------------------|:----------------------|:------------------|:------------------|
| LLM teacher + Reflexion | 50%         | 0.12M (5/5)          | 0.29M (5/5)        | not reached (0/5)     | 0.12M (5/5)       | 0.27M (5/5)       |
| LLM teacher + Reflexion | 80%         | 0.16M (5/5)          | 0.41M (3/5)        | not reached (0/5)     | 0.12M (5/5)       | 0.33M (5/5)       |
| LLM teacher             | 50%         | 0.14M (5/5)          | 0.31M (5/5)        | not reached (0/5)     | 0.12M (5/5)       | 0.25M (5/5)       |
| LLM teacher             | 80%         | 0.16M (5/5)          | 0.39M (3/5)        | not reached (0/5)     | 0.12M (5/5)       | 0.41M (5/5)       |
| Oracle teacher          | 50%         | 0.14M (5/5)          | 0.31M (5/5)        | 0.25M (5/5)           | 0.12M (5/5)       | 0.25M (5/5)       |
| Oracle teacher          | 80%         | 0.16M (5/5)          | 0.39M (3/5)        | 0.37M (5/5)           | 0.12M (5/5)       | 0.41M (5/5)       |
| PPO + RND               | 50%         | not reached (0/5)    | not reached (0/5)  | not reached (0/5)     | not reached (0/5) | not reached (0/5) |
| PPO + RND               | 80%         | not reached (0/5)    | not reached (0/5)  | not reached (0/5)     | not reached (0/5) | not reached (0/5) |
| PPO + count bonus       | 50%         | not reached (0/5)    | not reached (0/5)  | not reached (0/5)     | not reached (0/5) | not reached (0/5) |
| PPO + count bonus       | 80%         | not reached (0/5)    | not reached (0/5)  | not reached (0/5)     | not reached (0/5) | not reached (0/5) |
| PPO                     | 50%         | not reached (0/5)    | not reached (0/5)  | not reached (0/5)     | not reached (0/5) | not reached (0/5) |
| PPO                     | 80%         | not reached (0/5)    | not reached (0/5)  | not reached (0/5)     | not reached (0/5) | not reached (0/5) |
