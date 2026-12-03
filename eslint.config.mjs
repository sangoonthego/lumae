import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  // Override default ignores of eslint-config-next so frontend lint does not
  // crawl Python packages, research outputs, or sealed archive directories.
  globalIgnores([
    // Default ignores of eslint-config-next:
    ".next/**",
    "out/**",
    "build/**",
    "next-env.d.ts",
    // Non-frontend Python, research, and artifact directories:
    ".pytest_cache/**",
    ".pytest_tmp/**",
    "local_data/**",
    "research_outputs/**",
    "audit_outputs/**",
    "Source Code/**",
    "data_process/**",
    "backend/**",
    "scripts/**",
    "experiments/**",
    "docs/**",
  ]),
]);

export default eslintConfig;
