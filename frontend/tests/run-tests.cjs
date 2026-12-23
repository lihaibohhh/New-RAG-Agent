const { spawnSync } = require("node:child_process");
const { mkdtempSync, realpathSync, rmSync } = require("node:fs");
const { tmpdir } = require("node:os");
const path = require("node:path");

const temporaryRoot = realpathSync(tmpdir());
const build = mkdtempSync(path.join(temporaryRoot, "research-agent-web-tests-"));
try {
  const compilation = spawnSync(process.execPath, [
    require.resolve("typescript/lib/tsc.js"),
    "--target", "ES2022", "--module", "commonjs", "--moduleResolution", "node",
    "--lib", "ES2022,DOM,DOM.Iterable", "--strict", "--skipLibCheck",
    "--outDir", build, "src/sessionRuntime.ts", "src/api/agentClient.ts", "src/api/streamEventBuffer.ts",
  ], { stdio: "inherit" });
  if (compilation.status !== 0) {
    process.exitCode = compilation.status ?? 1;
  } else {
    const tests = spawnSync(process.execPath, ["--test", "tests/sessionRuntime.test.cjs", "tests/streamEventBuffer.test.cjs"], {
      stdio: "inherit",
      env: { ...process.env, FRONTEND_TEST_BUILD_DIR: build },
    });
    process.exitCode = tests.status ?? 1;
  }
} finally {
  if (path.dirname(path.resolve(build)) !== temporaryRoot ||
      !path.basename(build).startsWith("research-agent-web-tests-")) {
    throw new Error("Refusing to remove an unexpected test directory");
  }
  rmSync(build, { recursive: true, force: true });
}
