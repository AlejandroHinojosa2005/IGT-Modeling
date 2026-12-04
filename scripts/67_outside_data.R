# Paper 3, outside data (predictions/paper3_outside.md; registered https://doi.org/10.17605/OSF.IO/KVMXS): reads
# Ahn et al. (2014) into the pool's format. The files, downloaded after registration into data-raw/ahn2014/ from
# Figshare (rawData.zip, https://doi.org/10.6084/m9.figshare.1101324): IGTdata_healthy_control.txt,
# IGTdata_amphetamine.txt and IGTdata_heroin.txt, tab-separated, one row per trial with columns trial, deck (1-4 = decks
# A-D), gain, loss and subjID (layout from ReadMe.txt and each file's first line, the only parts read before this script).
# Prints only what the registration allows before any fit: the file layout, people per group, trials per person, and
# missing or impossible values. No choice or outcome is summarized.
# The registered rules:
#   - kept: everyone with 100 valid choices (trials 1-100 once each, a deck 1-4, gain and loss present); anyone else is
#     left out and listed (group, subject ID, number of trials). If more than 10% would be left out, nothing is
#     written: a dated note on shorter sessions comes first.
#   - a record that repeats another trial for trial (deck, gain and loss on all 100 trials): the second is left out.
#   - losses as negative numbers (negated if the files store them as positive); decks 1-4 = A-D; dollars as given.
#   - everyone kept is one sample; the group is kept only to describe the groups separately.
# People are in file order: controls, then amphetamine, then heroin, each in the order of first appearance.
# Writes data-raw/ahn2014/ahn2014.rds (never pushed; read by load_set("ahn2014") in script 43) and
# output/rnn/real_ahn2014.csv (git ignores it) for the networks (rnn/run_outside.py).
# Usage (from the project folder): Rscript scripts/67_outside_data.R
dir <- "data-raw/ahn2014"
files <- c(control = "IGTdata_healthy_control.txt", amphetamine = "IGTdata_amphetamine.txt", heroin = "IGTdata_heroin.txt")
stopifnot(all(file.exists(file.path(dir, files))))
cat("Paper 3, outside data: loading Ahn et al. (2014),", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n\nThe files:\n")
raw <- lapply(names(files), function(g) {
  x <- read.table(file.path(dir, files[[g]]), header = TRUE, sep = "\t", quote = "\"", stringsAsFactors = FALSE)
  cat(sprintf("  %-12s %-28s %5d rows; columns %s\n", g, files[[g]], nrow(x), paste(names(x), collapse = ", ")))
  stopifnot(setequal(names(x), c("trial", "deck", "gain", "loss", "subjID")))
  x$group <- g
  x
})
x <- do.call(rbind, raw)

# Missing or impossible values (counts only)
cat("\nMissing or impossible values (rows):\n")
cat(sprintf("  missing: trial %d, deck %d, gain %d, loss %d, subjID %d\n", sum(is.na(x$trial)), sum(is.na(x$deck)),
            sum(is.na(x$gain)), sum(is.na(x$loss)), sum(is.na(x$subjID) | x$subjID == "")))
cat(sprintf("  deck not 1-4: %d; trial not a whole number from 1 to 100: %d; gain below 0: %d\n",
            sum(!x$deck %in% 1:4, na.rm = TRUE), sum(!x$trial %in% 1:100, na.rm = TRUE), sum(x$gain < 0, na.rm = TRUE)))
loss_neg <- sum(x$loss < 0, na.rm = TRUE)
loss_pos <- sum(x$loss > 0, na.rm = TRUE)
cat(sprintf("  how losses are stored: %s\n", if (loss_pos == 0) "as negative numbers (kept)" else if (loss_neg == 0)
  "as positive numbers (negated here)" else "MIXED SIGNS"))
if (loss_pos > 0 && loss_neg > 0) stop("losses have both signs; decide how to read them in a dated note before going on")
if (loss_neg == 0) x$loss <- -x$loss

# One record per person (group + subject ID: IDs may repeat across groups)
x$key <- paste(x$group, x$subjID)
keys <- unique(x$key)
valid <- function(r) nrow(r) == 100 && setequal(r$trial, 1:100) && !anyDuplicated(r$trial) &&
  all(r$deck %in% 1:4) && !anyNA(r$gain) && !anyNA(r$loss)
recs <- lapply(keys, function(k) { r <- x[x$key == k, ]; r[order(r$trial), ] })
ok <- sapply(recs, valid)
grp <- sapply(recs, function(r) r$group[1])
ntr <- sapply(recs, nrow)
cat("\nPeople per group, and trials per person:\n")
for (g in names(files)) {
  tt <- table(ntr[grp == g])
  cat(sprintf("  %-12s %3d people; trials per person: %s\n", g, sum(grp == g),
              paste(sprintf("%s (%d)", names(tt), as.vector(tt)), collapse = ", ")))
}
left <- which(!ok)
cat(sprintf("\nLeft out (not 100 valid choices): %d of %d (%.1f%%)\n", length(left), length(keys), 100 * length(left) / length(keys)))
for (j in left) cat(sprintf("  %-12s subject %s: %d rows\n", grp[j], recs[[j]]$subjID[1], ntr[j]))
if (length(left) > 0.10 * length(keys))
  stop("more than 10% would be left out: nothing written (registered rule; a dated note on shorter sessions comes first)")

# Records that repeat another trial for trial
keep <- which(ok)
sig <- sapply(recs[keep], function(r) paste(r$deck, r$gain, r$loss, collapse = " "))
dup <- duplicated(sig)
cat(sprintf("Left out as repeats of another record: %d\n", sum(dup)))
for (j in which(dup)) cat(sprintf("  %-12s subject %s repeats %s subject %s\n", grp[keep[j]], recs[[keep[j]]]$subjID[1],
                                  grp[keep[match(sig[j], sig)]], recs[[keep[match(sig[j], sig)]]]$subjID[1]))
keep <- keep[!dup]

# The pool's format
mat <- function(v) t(sapply(recs[keep], function(r) r[[v]]))
d <- list(choice = unname(mat("deck")), win = unname(mat("gain")), loss = unname(mat("loss")),
          study = rep("Ahn2014", length(keep)), scheme = rep(4, length(keep)), group = unname(grp[keep]),
          subj_id = sapply(recs[keep], function(r) r$subjID[1]))
storage.mode(d$choice) <- "integer"
stopifnot(dim(d$choice) == c(length(keep), 100), all(d$choice %in% 1:4), all(d$loss <= 0), all(d$win >= 0))
saveRDS(d, file.path(dir, "ahn2014.rds"))
n <- length(keep)
dir.create("output/rnn", recursive = TRUE, showWarnings = FALSE)
write.csv(data.frame(player = rep(seq_len(n), each = 100), trial = rep(1:100, n), choice = as.vector(t(d$choice)),
                     win = as.vector(t(d$win)), loss = as.vector(t(d$loss)), study = rep(d$group, each = 100)),
          "output/rnn/real_ahn2014.csv", row.names = FALSE)
cat(sprintf("\nKept: %d people (%s). Written: %s and output/rnn/real_ahn2014.csv\n", n,
            paste(sprintf("%s %d", names(files), as.vector(table(factor(d$group, names(files))))), collapse = ", "),
            file.path(dir, "ahn2014.rds")))
