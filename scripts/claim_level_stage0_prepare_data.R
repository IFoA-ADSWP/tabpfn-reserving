#!/usr/bin/env Rscript
# Extract read-only CSV copies of the built-in SPLICE/SynthETIC test datasets
# into a temporary directory. Raw data are never committed.
#
# Usage:
#   Rscript scripts/claim_level_stage0_prepare_data.R \
#     --splice-rda  /tmp/SPLICE/data/test_incurred_dataset_noInf.rda \
#     --claims-rda  /tmp/SynthETIC/data/test_claim_dataset.rda \
#     --txn-rda     /tmp/SynthETIC/data/test_transaction_dataset.rda \
#     --out-dir     /tmp/claim-level-stage0-data
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) stop(paste("missing", flag))
  args[[i + 1L]]
}
splice_rda <- get_arg("--splice-rda")
claims_rda <- get_arg("--claims-rda")
txn_rda <- get_arg("--txn-rda")
out_dir <- get_arg("--out-dir")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

load_one <- function(path) {
  env <- new.env()
  load(path, envir = env)
  objs <- ls(env)
  if (length(objs) != 1L) stop(sprintf("%s contains %d objects", path, length(objs)))
  get(objs[[1L]], envir = env)
}

write.csv(load_one(splice_rda), file.path(out_dir, "splice_noInf.csv"), row.names = FALSE)
write.csv(load_one(claims_rda), file.path(out_dir, "synthetic_claims.csv"), row.names = FALSE)
write.csv(load_one(txn_rda), file.path(out_dir, "synthetic_txn.csv"), row.names = FALSE)
cat("wrote CSVs to", out_dir, "\n")
