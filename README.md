# lgtm-575

A fine-tune of Gemma 4 E4B that writes PR review comments as 5-7-5 haiku, distilled from Qwen3-30B-A3B-Instruct-2507's rewrites of human reviewer comments in the codereview-bench dataset.

The substantive deliverable is the eval harness, not the model. Format-constrained generation is a domain where loss curves are unreliable signals of project quality, so an honest harness is the methodologically interesting artifact. The harness measures three things: syllable validity (5-7-5 structure), issue-category preservation, and issue overlap between the haiku and the source review.

Status: early build. The eval harness is being built metric by metric (syllable validity first). Work in progress; not yet reproducible.

## License

To be added.
