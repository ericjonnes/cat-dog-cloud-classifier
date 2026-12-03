# Cat or Dog CNN

Flask web client and TensorFlow image classifier for Assignment 4. The network follows the assigned CNN tutorial's three convolution blocks, batch normalization, max pooling, dropout, and sigmoid output. It saves the best validation checkpoint as a `.keras` model. An untouched labeled test directory is used for final evaluation. The source dataset is [salader/dogsvscats](https://www.kaggle.com/datasets/salader/dogsvscats).

## Data and training

Download and unzip the Kaggle dataset. Its directory should contain `train/cats`, `train/dogs`, `test/cats`, and `test/dogs`. From this directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --data data/catsvsdogs --epochs 8
```

Training creates `models/cat_dog.keras` and `models/cat_dog.json` (test accuracy, loss, and label mapping). Submit the **actual trained `.keras` file** to D2L. Do not submit an untrained model. If the extracted archive has an additional `dogs_vs_cats` folder, point `--data` at that inner folder. The Kaggle dataset is excluded from Git.

If a training run is interrupted after its first checkpoint, run `python evaluate.py` to evaluate the best saved weights on the test set and make a smaller inference model. Run this only after training has stopped.

## Local service

After training, run `python app.py` and open http://localhost:5000. Or deploy the Dockerfile to a container host with at least 2 GB memory and persistent model file in the image. `GET /health` reports whether the model file is present. `POST /api/predict` accepts multipart form data named `image` and returns, for example, `{"label":"dog","confidence":0.9231}`. The sigmoid score means probability of dog because the training class order is `cats`, then `dogs`.

The upload accepts JPEG, PNG and WebP, with a 3 MB transfer cap, minimum 32×32 dimensions and maximum 12 million source pixels. It verifies the actual image bytes, applies EXIF orientation, converts to RGB, then center crops and resizes to 128×128. Training also center crops to 128×128. The network handles pixel scaling internally, so both training and inference pass unscaled 0–255 RGB pixel values. The model never receives an invalid image.

## Deploy and submit

Deployed in AWS us-east-1: [live classifier](https://yvih2mjvrf62ir5tjkqwz7rwmu0xpcep.lambda-url.us-east-1.on.aws/). The [public source repository](https://github.com/ericjonnes/cat-dog-cloud-classifier) contains the trained model. Held-out test accuracy was **73.32%** on 5,000 images. The public API returned `cat` and `dog` for labeled sample images and HTTP 400 for an invalid file. A first prediction on a new Lambda instance may take longer while TensorFlow loads; subsequent sampled predictions took about four seconds.

1. Train and evaluate the model and check `models/cat_dog.json` for real test metrics.
2. Commit the code and trained `models/cat_dog.keras` to a **public** GitHub repository (GitHub may require Git LFS if the model exceeds its file size limit). Keep the Kaggle data out of Git.
3. For AWS, create an ECR private repository named `cat-dog-cloud-classifier`. The included `buildspec.yml` builds the `Dockerfile.lambda` image and pushes it to that repository with CodeBuild. Create a CodeBuild project using this public GitHub repository as source, an Amazon Linux x86_64 managed build image, Docker privileged mode, and a service role with CloudWatch Logs and ECR push permissions. Start a build and wait for `SUCCEEDED`. Create a Lambda **container image** function from the ECR image in the same region. Start with 2048 MB memory and a 120-second timeout; tune from measured memory use and latency. Create a public Lambda Function URL with `AuthType: NONE` and the required resource policy permissions for public invocations. This one URL serves the web client and the API. See [AWS container image guide](https://docs.aws.amazon.com/lambda/latest/dg/images-create.html) and [AWS Lambda Web Adapter](https://github.com/aws/aws-lambda-web-adapter). The normal `Dockerfile` is for conventional container hosts.
4. Confirm `/health`, test a cat image, test a dog image, and test an invalid upload on the **public URL**. A public endpoint can incur usage charges; check your account's free-tier and billing status before leaving it active.
5. Submit the public GitHub repo URL, the public working site URL, and the `.keras` model file to D2L. The revised resume is optional.

Resume bullet after deployment: “Built and deployed a Flask web app that classifies cat and dog photos with a TensorFlow CNN; trained and evaluated the model on labeled images and added image validation for uploads.” Add your measured test accuracy only after you have actually trained and evaluated it.
