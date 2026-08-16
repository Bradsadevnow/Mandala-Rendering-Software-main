/**
 * mrs/packages index — re-export hub used by the FMCE test suites
 * (they import from "../../../../.." relative to src/fmce/<module>/test/).
 * Reconstructed 2026-08-16 after the repo slim-down; delegates to the
 * canonical FMCE module index inside renderer-core.
 */
export * from "./renderer-core/src/fmce/index.js";
