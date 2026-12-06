# ogbn-arxiv pretrained models

The three unchanged checkpoint files are used by the frozen-model inference experiment. Their original training histories and manifests are included. The source training program is in [reproduction](../../reproduction/ignn_arxiv_train.py); its original MIT license is retained there. Training uses the official OGB split, full-batch cross-entropy, Adam (learning rate 0.01, weight decay 0.0001), width 32, rho 0.95, 200 epochs, and best validation accuracy for checkpoint selection. The original training runs used CPU and seeds 0, 1, 2.

The checkpoint Git blob identifiers are:
- Seed 0: `3333089d84d902be54cd826397c9b84a4648bf66`
- Seed 1: `56ef4dd5b1b5605236277a3c21e0fef85f8273e5`
- Seed 2: `971f0afbbd27fc913e48ee2d014f2fc422ce1c63`

The original source revision is `daf5f9b833e876953a5addb0b2179ed816714a75`. The bundled checkpoint identities are checked by the inference program. Retraining need not regenerate byte-identical weights. No additional repository is required to use these files.
