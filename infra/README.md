# Infrastructure as Code (Terraform)

Terraform manages the GCP resources of project `credit-fraud-mlops` (previously created by hand and adopted into remote state).

| File | Resources |
|---|---|
| `apis.tf` | Enabled APIs (iam, iamcredentials, sts, artifactregistry, run, storage) |
| `storage.tf` | DVC bucket (protected, `prevent_destroy`) and models bucket |
| `artifact_registry.tf` | Docker repo `credit-fraud` with cleanup policies (keep latest 5, delete older than 1 day) |
| `iam.tf` | Service accounts `github-dvc` (deployer) and `fraud-api` (Cloud Run runtime) + all role bindings |
| `wif.tf` | Workload Identity pool `github` + OIDC provider `github-provider`, restricted to the GitHub repo |
| `outputs.tf` | Every GitHub variable/secret value and the DVC remote URL |

The Cloud Run service `credit-fraud-api` is intentionally NOT managed here: GitHub Actions
(`.github/workflows/cicd.yml`) deploys it.

Prerequisites: `terraform >= 1.5`, `gcloud` logged in (`gcloud auth login` and
`gcloud auth application-default login`) with Owner (or equivalent) on the project.
All commands are PowerShell.

## Adopting the existing infrastructure

### 1. Bootstrap the state bucket (once, by hand)

Terraform cannot create the bucket that stores its own state. Versioning allows rolling back a bad state write.

```powershell
gcloud storage buckets create gs://credit-fraud-mlops-tfstate --project=credit-fraud-mlops --location=asia-southeast1 --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets update gs://credit-fraud-mlops-tfstate --versioning
```

This bucket is deliberately not managed by Terraform, so `terraform destroy` never touches the state.

### 2. Initialise

```powershell
cd infra
Copy-Item terraform.tfvars.example terraform.tfvars   # defaults already match the existing resources
terraform init
```

### 3. Plan

```powershell
terraform plan
```

Expected result: `Plan: 20 to import, 0 to add, 2 to change, 0 to destroy.`

- Every resource is shown as `will be imported`. If anything shows `will be created` or
  `must be replaced`, stop: a name/location in `terraform.tfvars` does not match reality.
- 0 to destroy is mandatory. Never apply a plan that destroys a bucket or service account.
- The 2 in-place changes are harmless:
  1. `google_storage_bucket.models`: `force_destroy false -> true`. This flag exists only in Terraform
     state; the bucket itself is not modified.
  2. `google_artifact_registry_repository.docker`: the `delete-old` cleanup policy shows
     `tag_state TAG_STATE_UNSPECIFIED -> ANY`. The API treats both as "any tag state", so behaviour is
     unchanged (keep latest 5, delete older than 1 day, dry run off).

### 4. Apply

```powershell
terraform apply
```

Imported resources are written to the remote state; only the two changes above are applied.

### 5. After the first apply

Once the initial adoption apply succeeded, `imports.tf` was removed (all resources now live in remote state).

No GitHub secret or variable needs to change, because names and the WIF provider are unchanged.
To double-check them:

```powershell
terraform output github_variables
terraform output github_secrets
terraform output dvc_remote_url
```

| Kind | Name | Terraform output |
|---|---|---|
| Variable | `GCP_PROJECT_ID`, `GCP_REGION`, `GAR_REPOSITORY`, `CLOUD_RUN_SERVICE`, `MODEL_BUCKET`, `CLOUD_RUN_SA`, `GCS_BUCKET` | `github_variables.<NAME>` |
| Secret | `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT` | `github_secrets.<NAME>` |

### 6. Day-2 operations

- Change infrastructure by editing the `.tf` files, then `terraform plan` and `terraform apply`.
  Avoid console changes: they cause drift that `terraform plan` will show.
- `terraform destroy` fails on the DVC bucket because of `prevent_destroy = true`. This is intended.
  To remove it on purpose, first back up the data (`dvc fetch --all-commits`, `dvc status -c`), then remove the
  `lifecycle` block and set `force_destroy = true` in `storage.tf`, apply, and only then destroy.
- The models bucket has `force_destroy = true`: destroying it deletes the serving artifacts (they can be
  republished by the retrain workflow).
- Artifact Registry cleanup policies run for real (`cleanup_policy_dry_run = false`).
- State lives in `gs://credit-fraud-mlops-tfstate/terraform/state` (versioned; list versions with
  `gcloud storage ls -a`). `terraform.tfvars`, state files and `.terraform/` are git-ignored;
  commit `.terraform.lock.hcl`.

## Recreating from scratch (new project)

For an empty project, do steps 1 to 4 with your own values in
`terraform.tfvars` (project, bucket names must be globally unique, and the backend bucket name in `backend.tf`).
Then:

```powershell
cd ..
dvc push --all-commits
gcloud storage cp models/fraud_pipeline.onnx models/metrics.json gs://<models bucket>/
```

Set the GitHub variables/secrets from `terraform output` (step 5) and run the CI/CD workflow to deploy
Cloud Run. Note: deleted WIF pool/provider IDs stay reserved for about 30 days, so use different
`wif_pool_id` / `wif_provider_id` values if you recreate them in a project where they were just deleted.
