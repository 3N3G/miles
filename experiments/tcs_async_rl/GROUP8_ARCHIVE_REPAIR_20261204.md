# Terminal archive repair

Training586789 completed23 optimizer updates and saved actual checkpoint22. Its terminal archive failed after the accumulated Hub directory `rollout_data/completed_samples` reached the service's10000-file limit. This is an upload-layout failure, not a failed optimizer update. Evaluation592549 is already queued under the approved plan.

Preserve the used experiment configuration, original AMD data and checkpoint, all existing Hub revisions, the archive index and failed-upload evidence. Make no GPU submission or job change. Leave the healthy evaluation scorer, tunnel and supervisor running.

The repair adds an opt-in archive layout manifest. New uploads map each immediate child of the overflowing directory into a sibling directory with256 filename-hash subdirectories. A temporary hardlink view lets the existing `push-run` transport upload the exact original bytes. The original VM paths stay fixed. Existing Hub files are not deleted. New receipts record the remote path, immutable commit, original relative path, size and SHA256. Legacy receipts keep their original paths.

Test the mapping, immutable hash verification and upload-view preservation. Then stop only this session's failed training finalizer and its stalled prefetch helper. Resume terminal finalization under the same ownership lock with128MiB transport batches. This changes only archival transport. It runs no scorer, inference engine or optimizer. Afterward verify runtime acceptance, the actual checkpoint inventory, all consumed traces, the final immutable snapshot and23 W&B points with correct optimizer axes and finished state. Compare the approved matched screens when592549 completes.
