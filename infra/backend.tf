# Remote state lives in a bootstrap bucket that is created ONCE by hand with gcloud
# (Terraform cannot create the bucket that stores its own state). See infra/README.md, step 3.
terraform {
  backend "gcs" {
    bucket = "credit-fraud-mlops-tfstate"
    prefix = "terraform/state"
  }
}
