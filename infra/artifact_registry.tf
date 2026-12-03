resource "google_artifact_registry_repository" "docker" {
  project       = var.project_id
  location      = var.region
  repository_id = var.gar_repository
  format        = "DOCKER"
  description   = "Serve images"

  cleanup_policy_dry_run = false

  # Always keep the 5 most recent versions...
  cleanup_policies {
    id     = "keep-latest-5"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }

  # ...and delete everything else older than one day.
  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      older_than = "86400s"
      tag_state  = "ANY" # API stores TAG_STATE_UNSPECIFIED; the provider treats it as ANY
    }
  }

  depends_on = [google_project_service.enabled]
}
