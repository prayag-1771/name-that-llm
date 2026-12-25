import resumable
from rehearsal import rehearse

run = resumable.Run(); rehearse("reader_jax", 9, NTL_KEEP="8"); run.finish()
