# --- GitHub Actions variables (Settings -> Secrets and variables -> Actions -> Variables)

output "github_variables" {
  description = "Values for GitHub Actions repository VARIABLES, keyed by variable name."
  value = {
    GCP_PROJECT_ID    = var.project_id
    GCP_REGION        = var.region
    GAR_REPOSITORY    = google_artifact_registry_repository.docker.repository_id
    CLOUD_RUN_SERVICE = var.cloud_run_service
    MODEL_BUCKET      = google_storage_bucket.models.name
    CLOUD_RUN_SA      = google_service_account.runtime.email
    GCS_BUCKET        = google_storage_bucket.dvc.name
  }
}

# --- GitHub Actions secrets (not really secret, but configured as secrets in the workflows)

output "github_secrets" {
  description = "Values for GitHub Actions repository SECRETS, keyed by secret name."
  value = {
    GCP_WORKLOAD_IDENTITY_PROVIDER = google_iam_workload_identity_pool_provider.github.name
    GCP_SERVICE_ACCOUNT            = google_service_account.deployer.email
  }
}

output "dvc_remote_url" {
  description = "URL for `dvc remote modify`; matches .dvc/config."
  value       = "gs://${google_storage_bucket.dvc.name}/dvc"
}
