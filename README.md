# Assignment 5 — GPT Post-Training with Reinforcement Learning

This project post-trains the word-level GPT from the Practical GPT class activity using REINFORCE. The model samples an eight-word continuation. The reward is 0.5 for starting with `the` and 0.5 for ending with `said`.

## Run with Docker

From the repository root, build and start the API.

```bash
docker build -t apan5560-assignment5 .
docker run --rm -p 8000:80 apan5560-assignment5
```

The container listens on port 80, which is mapped to port 8000 on the host. The repository includes the trained checkpoint at `models/gpt_rl.pt`. Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API.

## Generate a continuation

```bash
curl -X POST http://127.0.0.1:8000/gpt/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"they entered the room"}'
```

The following HTTP 200 response was observed in the Docker test.

```json
{
  "continuation": "the count said the count the count said",
  "format_match": true
}
```

Responses vary with sampling. `format_match` reports whether the generated continuation satisfies both word constraints.

## Training and evaluation

[Practical_GPT.ipynb](Practical_GPT.ipynb) contains baseline training, RL post-training, checkpoint export, and evaluation. Each evaluation sampled 16 continuations for each of four prompts held out from RL training.

| Model | Full format matches | Mean reward |
| --- | ---: | ---: |
| Baseline | 0/64 (0.0%) | 0.062 |
| After 120 RL steps | 1/64 (1.6%) | 0.289 |
| After 360 RL steps | 18/64 (28.1%) | 0.586 |

The API uses the 360-step checkpoint. Some continuations repeat phrases, as the reward measures the requested format.

## Assignment 4 endpoints

### Energy-based image generation

Endpoint: `GET /generate-energy`

Optional parameter: `num_samples`, an integer from 1 to 4 (default: 1).

The endpoint starts from random images and uses 400 steps of Langevin
sampling to generate low-energy images.

Example:

```text
http://127.0.0.1:8000/generate-energy?num_samples=1
```

### Diffusion image generation

Endpoint: `GET /generate-diffusion`

Optional parameter: `num_samples`, an integer from 1 to 4 (default: 1).

The endpoint starts from random noise and uses the trained EMA network
with 100 reverse diffusion steps to generate images.

Example:

```text
http://127.0.0.1:8000/generate-diffusion?num_samples=1
```

Both endpoints return JSON containing `num_samples`, `image_shape`, and
image pixel values. The image shape is `[3, 32, 32]` in channel-first
order, and pixel values are scaled to `[0, 1]`.

Generation runs on the CPU in Docker, so a request may take some time.

## Models and training

Both new models were trained on the CIFAR-10 training dataset.

- **Energy model:** A convolutional network assigns an energy score to
  an image. Training uses contrastive divergence, a sample buffer, and
  Langevin sampling. The deployed weights are
  `models/energy_cifar10_buffer.pth`.
- **Diffusion model:** A U-Net predicts noise at different diffusion
  times. The implementation uses a cosine noise schedule and an
  exponential moving average (EMA) network for generation. The deployed
  weights are `models/diffusion_course_cifar10.pth`.

Generated samples are low-resolution and can be blurry.

### Run training

With Python 3.11 or later and `uv` installed:

```bash
uv sync --frozen
uv run python train_energy.py
uv run python train_diffusion_course.py
```

The scripts download CIFAR-10 into `data/` if needed and save weights
to the `models/` directory. Running a training script overwrites its
corresponding deployed weights.

The diffusion model included in the repository was trained for one epoch,
then for four additional epochs after reloading its weights. The optimizer
was reinitialized for the second run. The script is configured to train
from scratch for five epochs, so it may not produce identical results.

## Existing endpoints

- `POST /embedding`: returns a spaCy word embedding.
- `POST /classify`: accepts an image upload and predicts a CIFAR-10 class.
- `GET /generate`: generates MNIST-like digit images.

## Project files

- `app/energy_model.py`: energy network and Langevin sampling.
- `train_energy.py`: CIFAR-10 energy model training script.
- `app/diffusion_course.py`: U-Net, diffusion process, and EMA model.
- `train_diffusion_course.py`: CIFAR-10 diffusion training script.
- `app/main.py`: FastAPI application and endpoints.
- `models/`: trained model weights used by the API.
- `Dockerfile`: Docker deployment configuration.
- `pyproject.toml` and `uv.lock`: Python dependencies.

