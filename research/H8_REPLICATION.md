# Independent model initializations

A local protocol committed before execution specified three fresh training seeds, three fresh evaluation seeds and 300 updates per model. Goal hits for planning versus reactive control were seed 103: 52/96 versus 96/96, seed 211: 62/96 versus 96/96, seed 307: 58/96 versus 96/96. Each trained model faced the same 96 evaluation worlds. The prespecified criterion required a positive difference for every model. The observed differences failed that criterion. The shared worlds preclude treating all 288 model-world pairs as independent environmental samples.

Protocol: configs/h8-replication.json. Execute: python -m scripts.h8_replication. Raw results and checkpoints: results/h8-replication/.