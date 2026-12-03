variable "project_id" {
  description = "GCP project ID."
  type        = string
  default     = "credit-fraud-mlops"
}

variable "region" {
  description = "Region for Artifact Registry, the models bucket and Cloud Run."
  type        = string
  default     = "asia-southeast1"
}

variable "dvc_bucket_location" {
  description = "Location of the DVC remote bucket."
  type        = string
  default     = "US-CENTRAL1"
}

variable "github_repo" {
  description = "GitHub repository (owner/name) allowed to impersonate the deployer service account."
  type        = string
  default     = "HongSon507/CreditFraud-Detection"
}

variable "dvc_bucket_name" {
  description = "Bucket used as the DVC remote (data under dvc/)."
  type        = string
  default     = "credit-fraud-mlops-dvc"
}

variable "models_bucket_name" {
  description = "Bucket holding fraud_pipeline.onnx and metrics.json (mounted by Cloud Run)."
  type        = string
  default     = "credit-fraud-mlops-models"
}

variable "gar_repository" {
  description = "Artifact Registry Docker repository name."
  type        = string
  default     = "credit-fraud"
}

variable "cloud_run_service" {
  description = "Cloud Run service name. Deployed by GitHub Actions, only referenced here for outputs."
  type        = string
  default     = "credit-fraud-api"
}

variable "deployer_sa_id" {
  description = "Account ID of the service account used by GitHub Actions."
  type        = string
  default     = "github-dvc"
}

variable "runtime_sa_id" {
  description = "Account ID of the Cloud Run runtime service account."
  type        = string
  default     = "fraud-api"
}

# These match the existing (manually created) pool and provider, which Terraform adopts.
variable "wif_pool_id" {
  description = "Workload Identity pool ID."
  type        = string
  default     = "github"
}

variable "wif_provider_id" {
  description = "Workload Identity OIDC provider ID."
  type        = string
  default     = "github-provider"
}
