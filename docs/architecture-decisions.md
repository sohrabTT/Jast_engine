# Architecture Decisions

## ADR-001: CPU-first MVP

Jast starts on CPU so it can be developed and benchmarked on a 16 GB RAM laptop without a discrete GPU.

## ADR-002: Independent engine direction

Jast is intended to be an independent engine. Existing open-source projects may be used later as references or baselines, but the MVP architecture should not depend on a fork.

## ADR-003: Text-only initial scope

The first version supports text generation only. Image, audio, video, and multimodal support are deferred.

## ADR-004: Optimization lab is future scope

The self-improving optimization system is part of the long-term vision, but MVP work begins with a stable, benchmarkable inference core.
