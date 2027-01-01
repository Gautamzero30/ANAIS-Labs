# ANAIS-Labs
Labs for ANAIS by Naami

| Notebook | Topic | What is completed |
|---|---|---|
| [ANAIS_crooked_scanner_student.ipynb](ANAIS_crooked_scanner_student.ipynb) | CNNs on the Devanagari Handwritten Character Dataset (DHCD): classification, rotation estimation and data augmentation | Exercises 1–5 and the discussion answers |
| [lab_exercise2_vae.ipynb](lab_exercise2_vae.ipynb) | Autoencoders, overcomplete autoencoders, VAEs and latent-space classification on DHCD | Autoencoder architecture, early stopping, VAE sampling and latent interpolation, classifier heads on fully connected and convolutional latents, and fine-tuning the encoder |
| [GNN_Tutorial.ipynb](GNN_Tutorial.ipynb) | Graph neural networks: the WL test, message passing, GIN/GCN/GAT layers, node classification on Cora, random-walk encodings and graph diffusion | Exercises 1–8 |
| [gfm_practical.ipynb](gfm_practical.ipynb) | Graph foundation models: exact SBM posteriors, a label-permutation-equivariant Mini-GFM, training on synthetic SBM priors and transfer to Cora, CiteSeer and WebKB without node features | All tasks and the discussion answers |

All notebooks are designed for Google Colab with a T4 GPU runtime. Run the cells from top to bottom.

`mini_agent/` is a small offline tool-using agent (think, act, observe) with a rule-based planner. Run `python mini_agent/agent.py "what is 15% of 80 then convert 10 km to miles"`, add `--json` for a JSON trace, or `-i` to chat. Tests: `python -m unittest mini_agent/test_agent.py`.
