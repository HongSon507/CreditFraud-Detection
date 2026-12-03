# DVC remote: holds the training data and pipeline outputs. Protected from deletion.
resource "google_storage_bucket" "dvc" {
  name                        = var.dvc_bucket_name
  project                     = var.project_id
  location                    = var.dvc_bucket_location
  force_destroy               = false
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  lifecycle {
    prevent_destroy = true
  }

  depends_on = [google_project_service.enabled]
}

# Serving artifacts (fraud_pipeline.onnx + metrics.json), mounted read-only by Cloud Run.
# Fully reproducible from DVC / CT workflow, so it may be destroyed with its content.
resource "google_storage_bucket" "models" {
  name                        = var.models_bucket_name
  project                     = var.project_id
  location                    = var.region
  force_destroy               = true
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  depends_on = [google_project_service.enabled]
}
