# Adopt the infrastructure that was originally created by hand with gcloud.
# Import blocks are idempotent: once the resources are in the state, they are no-ops
# and this file can be kept or deleted.
#
# IDs are literals (import IDs cannot reference variables); keep them in sync with
# variables.tf if names ever change.

locals {
  import_project   = "credit-fraud-mlops"
  import_deployer  = "github-dvc@credit-fraud-mlops.iam.gserviceaccount.com"
  import_runtime   = "fraud-api@credit-fraud-mlops.iam.gserviceaccount.com"
  import_ar_repo   = "projects/credit-fraud-mlops/locations/asia-southeast1/repositories/credit-fraud"
  import_wif_pool  = "projects/credit-fraud-mlops/locations/global/workloadIdentityPools/github"
  import_principal = "principalSet://iam.googleapis.com/projects/575739263490/locations/global/workloadIdentityPools/github/attribute.repository/HongSon507/CreditFraud-Detection"
}

# --- APIs ---------------------------------------------------------------------

import {
  for_each = toset(local.services)
  to       = google_project_service.enabled[each.value]
  id       = "${local.import_project}/${each.value}"
}

# --- Storage and Artifact Registry -------------------------------------------

import {
  to = google_storage_bucket.dvc
  id = "credit-fraud-mlops-dvc"
}

import {
  to = google_storage_bucket.models
  id = "credit-fraud-mlops-models"
}

import {
  to = google_artifact_registry_repository.docker
  id = local.import_ar_repo
}

# --- Service accounts ---------------------------------------------------------

import {
  to = google_service_account.deployer
  id = "projects/${local.import_project}/serviceAccounts/${local.import_deployer}"
}

import {
  to = google_service_account.runtime
  id = "projects/${local.import_project}/serviceAccounts/${local.import_runtime}"
}

# --- IAM bindings -------------------------------------------------------------

import {
  to = google_storage_bucket_iam_member.deployer_dvc
  id = "b/credit-fraud-mlops-dvc roles/storage.objectAdmin serviceAccount:${local.import_deployer}"
}

import {
  to = google_storage_bucket_iam_member.deployer_models
  id = "b/credit-fraud-mlops-models roles/storage.objectAdmin serviceAccount:${local.import_deployer}"
}

import {
  to = google_storage_bucket_iam_member.runtime_models_viewer
  id = "b/credit-fraud-mlops-models roles/storage.objectViewer serviceAccount:${local.import_runtime}"
}

import {
  to = google_project_iam_member.deployer_run_admin
  id = "${local.import_project} roles/run.admin serviceAccount:${local.import_deployer}"
}

import {
  to = google_artifact_registry_repository_iam_member.deployer_writer
  id = "${local.import_ar_repo} roles/artifactregistry.writer serviceAccount:${local.import_deployer}"
}

import {
  to = google_service_account_iam_member.deployer_acts_as_runtime
  id = "projects/${local.import_project}/serviceAccounts/${local.import_runtime} roles/iam.serviceAccountUser serviceAccount:${local.import_deployer}"
}

import {
  to = google_service_account_iam_member.github_impersonates_deployer
  id = "projects/${local.import_project}/serviceAccounts/${local.import_deployer} roles/iam.workloadIdentityUser ${local.import_principal}"
}

# --- Workload Identity Federation ---------------------------------------------

import {
  to = google_iam_workload_identity_pool.github
  id = local.import_wif_pool
}

import {
  to = google_iam_workload_identity_pool_provider.github
  id = "${local.import_wif_pool}/providers/github-provider"
}
