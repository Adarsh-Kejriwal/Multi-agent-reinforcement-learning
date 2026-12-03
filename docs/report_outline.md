# Report outline
1. Problem statement and motivation (SIH26176, collaborative decision support)
2. Related work: IQL, VDN, QMIX, MADDPG, MAPPO, CTDE paradigm
3. Environment design: state, observation, action, reward, why priority-3 needs coordination
4. Methods: algorithm descriptions, hyperparameters, parameter sharing, training setup
5. Experiments: baselines, 3+ seeds, metrics (return, resolve rate, collisions, response time)
6. Results: learning curves, comparison table, ablations, scalability (3/5/8 agents)
7. Analysis: where coordination helps, failure cases (clumping, reward hacking)
8. Limitations and future work (communication, real dispatch data, RNN policies)
9. Conclusion; appendix with hyperparameters and reproduction commands
