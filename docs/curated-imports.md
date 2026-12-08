# Curated video imports

User-selected uploads can be explicitly included in searches regardless of dialogue
language. Put their clip IDs in `curated_clips.txt`, one per line, in the active
library root. The language loader applies this list after validating CSV coverage.
The original language CSV stays intact; only the in-memory category becomes
`curated`, with the recorded language preserved. Ordinary clips retain the usual
language rules. Subject filtering still applies to all objects.

This policy was requested for the 21-video Drive batch on 2026-12-07 (local time).
Do not invent English transcripts or English language labels for imported videos.
Untranscribed uploads should retain explicit provenance in their annotation JSON.

For videos without official annotations, first detect shot boundaries and produce
the existing annotation schema. Prepare a separate batch library, then run the
existing keyframe extraction, Mask2Former + SAM2 segmentation, CLIP/shape features,
and BiRefNet saliency stages. Keep source filenames and content hashes in a private
manifest outside the repository. Remux compatible videos to MP4; preserve the
uploaded originals when transcoding is needed for browser playback.

Merge the batch with existing clip metadata and parts in a separate library
generation. Rebuild the consolidated index, PCA, and subject index there. Check
language coverage, all uploaded clip IDs, source video paths, and a real query
before switching the app. The previous generation should remain available until
the new one has been verified.
