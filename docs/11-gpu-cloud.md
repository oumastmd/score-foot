# Cloud GPUs for training

Comparison of December 4, 2026, for the fine-tuning of RF-DETR (phase 5 of [10-refactoring-plan.md](10-refactoring-plan.md)). **The prices mostly come from 2026 comparison sites, which do not always agree with each other: confirm them on each provider's website before paying.** No account was created.

## Need

Fine-tune RF-DETR Medium on tiles of SoccerTrack v2 or TeamTrack (a few thousand images). A **24 GB** card (RTX 4090, L4, L40S) is enough to start; an **A100 80 GB** allows training at a higher resolution. Estimate to check on the first attempt: **2 to 10 GPU hours per training**. (Measured on December 8, 2026: a 10-epoch ball-detector training on about 2,400 tiles took 35 minutes on a Kaggle T4.)

## Comparison

| Provider | Type | GPU and indicative price / hour | Strengths | Weaknesses |
|---|---|---|---|---|
| **Kaggle** | Free | T4 (16 GB), **30 GPU hours and 20 TPU hours per week** (quota of our account, checked on December 4, 2026), 12 h sessions | Free, perfect to test the script | Old cards, slow; variable quota; queue of up to many hours |
| **Google Colab** | Pay as you go | $10 for 100 units; T4 ≈ $0.12/h, A100 40 GB ≈ $0.54/h | Simple | Sessions sometimes cut; changing prices |
| **RunPod** (Community Cloud) | Rental | RTX 4090 ≈ $0.34, L40S ≈ $0.79, A100 80 GB ≈ $1.19 to $1.39, H100 ≈ $1.99 to $2.69 | Best price/simplicity ratio | Machines from third-party hosts |
| **RunPod** (Secure Cloud) | Rental | RTX 4090 ≈ $0.74 to $0.89, A100 ≈ $1.59 to $1.79, H100 ≈ $2.89 to $4.39 | Certified data centers | About 2 times more expensive |
| **Vast.ai** | Marketplace | RTX 4090 ≈ $0.22 to $0.35, A100 80 GB ≈ $0.50 to $0.80, H100 from ≈ $0.90 to $1.60 | The cheapest | Reliability varies with the host |
| **Lambda** | Managed cloud | A100 ≈ $1.29 to $2.79, H100 ≈ $3.99 | Reliable, simple | No RTX 4090; often full |
| **Modal** | Pay per second | A100 ≈ $2.50, H100 ≈ $3.95 | $30 of free credit per month; nothing runs idle | More expensive per hour |
| **Scaleway** (France) | European cloud | L4 €0.79, L40S €1.47, H100 €2.73 to €2.87 | Servers in Paris, GDPR, stable prices | More expensive than RunPod or Vast |
| **OVHcloud** (France) | European cloud | L40S ≈ €0.70 to €1.80, H100 ≈ $2.99 to €3.33 | European, outgoing traffic included | Prices vary a lot between sources |
| **Hetzner** (Germany) | Monthly server | RTX 4000 Ada ≈ €184/month | Cheap when used continuously | No hourly rental; card too modest |

## Real measurement: Kaggle versus the Mac (December 4, 2026)

Same test bench on both machines: 50 images (10 per reference extract), same code (scripts `scripts/kaggle/banc_detecteurs.py` and `preparer_banc.py` of commit 8285187, since replaced by campaigns, see [13-kaggle.md](13-kaggle.md)). On Kaggle: private dataset `score-foot-banc-detecteurs`, private notebook `score-foot-banc-detecteurs-gpu`, launched by the `kaggle` tool.

| Detector | Mac recall | Kaggle recall | Time / image Mac (M5 Pro, MPS) | Time / image Kaggle (Tesla T4, CUDA) |
|---|---|---|---|---|
| RF-DETR Medium, 1088 tiles, float32 | 98.9% | 98.9% | 0.72 s | 0.74 s |
| **RF-DETR Medium, 1088 tiles, float16** | 98.9% | 98.8% | 0.32 s | **0.23 s** |
| YOLO11m, 4096 px (AGPL, reference) | 97.7% | 97.7% | **0.18 s** | 0.37 s |

- **The results are identical** on both machines (within 0.1 point in float16): the code moves without surprises.
- **RF-DETR in float16 is 27% faster on the T4** than on the Mac. YOLO is 2 times faster on the Mac.
- Total duration of the notebook: about 3 min 30 of GPU (installation and weight download included), out of a quota of 30 h per week.
- **Conclusion**: Kaggle's free GPU is no more powerful than the Mac for plain detection. Its interest is **training** (CUDA, the normal path of RF-DETR) and **freeing the Mac** during long computations (full matches).

## Estimated cost of a training

| Configuration | Price / h | 5 h of training | 20 tuning attempts |
|---|---|---|---|
| RTX 4090 on Vast.ai or RunPod Community | $0.22 to $0.35 | $1 to $2 | $20 to $35 |
| A100 80 GB on RunPod Community | $1.19 to $1.39 | $6 to $7 | $120 to $140 |
| L40S at Scaleway | €1.47 | ≈ €7 | ≈ €150 |

## Recommendation

1. **Test for free on Kaggle** that the training script works, on few images. ✅ (done, see above)
2. **Train on RunPod** (RTX 4090 on Community Cloud, or A100 80 GB if memory is lacking). The training data is **public** (SoccerTrack v2 CC BY 4.0, TeamTrack): a Community Cloud machine raises no confidentiality problem. Vast.ai is even cheaper but less predictable.
3. **Later, for customers' videos** (SaaS version): a **European** provider (Scaleway or OVHcloud, in France), because of the GDPR and local data-protection rules. Never customers' videos on private individuals' machines.

Precautions:
- On RunPod and Vast.ai, you pay as long as the machine is on, even idle: stop it at the end of the training, or use Modal (per-second billing).
- Check the terms of use of Kaggle and Colab before a commercial use of their free offer.
- Note each trained model and its data in the log of [09-licenses.md](09-licenses.md).

## Sources

- [Thunder Compute: RunPod pricing 2026](https://www.thundercompute.com/blog/runpod-pricing-vs-thunder-compute)
- [Hackceleration: RunPod pricing 2026](https://hackceleration.com/labs/runpod-pricing)
- [Tech Insider: RunPod, Lambda, Vast.ai 2026](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/)
- [Layer3Labs: RunPod](https://www.layer3labs.io/guides/is-runpod-worth-it)
- [PromptQuorum: RunPod review](https://www.promptquorum.com/power-local-llm/runpod-review)
- [Vantaige: Vast.ai review](https://vantaige.io/ai-tool/vast-ai)
- [AI Cost Calculators: GPU cloud comparison](https://aicostcalculators.com/gpu-cloud-pricing-comparison/)
- [Stork: RunPod alternatives](https://www.stork.ai/blog/runpod-alternatives-gpu-cloud-2026)
- [Qovery: European GPU clouds 2026](https://www.qovery.com/blog/best-european-gpu-clouds-self-hosting-llms-2026)
- [Compute Prices: Scaleway](https://computeprices.com/providers/scaleway)
- [PromptQuorum: European GPU clouds and GDPR](https://www.promptquorum.com/local-llms/eu-cloud-gpu-gdpr-2026)
- [Compute Comparison: OVHcloud and Scaleway](https://computecomparison.com/compare-gpu-cloud-providers/ovhcloud-vs-scaleway)
- [GPU Hosted: best GPU cloud in Europe](https://gpuhosted.com/en/best-gpu-cloud-europe/)
- [GetDeploying: Hetzner and Scaleway](https://getdeploying.com/hetzner-vs-scaleway)
- [GPU per Hour: free GPUs in 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [AI Credit Mart: Kaggle GPU quota](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/)
- [McCormick ML: Colab GPUs and pricing](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
