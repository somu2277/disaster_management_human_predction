import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import { build } from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

const frontendDir = path.resolve(import.meta.dirname, "..");
const outFile = path.join(frontendDir, "node_modules", ".cache", "mockIndicators.bundle.mjs");

await build({
  entryPoints: [path.join(frontendDir, "src", "components", "MockIndicators.jsx")],
  bundle: true,
  format: "esm",
  platform: "node",
  outfile: outFile,
  external: ["react"],
});

const { MockBadge, MockModeBanner, isAnyServiceMockMode } = await import(
  pathToFileURL(outFile).href
);

test("renders full-width red banner text whenever any service reports mock_mode=true", () => {
  const cases = [
    { mock_mode: true, services: {} },
    { mock_mode: false, services: { damage_service: { mock_mode: true } } },
    { mock_mode: false, services: { survivor_service: { mock_mode: true } } },
  ];

  for (const health of cases) {
    assert.equal(isAnyServiceMockMode(health), true);
    const html = renderToStaticMarkup(React.createElement(MockModeBanner, { health }));
    assert.match(html, /role="alert"/);
    assert.match(html, /class="mock-banner"/);
    assert.ok(html.includes("MOCK MODE: predictions are NOT from a trained model."));
  }
});

test("hides banner when all services report mock_mode=false", () => {
  const health = {
    mock_mode: false,
    services: {
      damage_service: { mock_mode: false },
      survivor_service: { mock_mode: false },
    },
  };
  assert.equal(isAnyServiceMockMode(health), false);
  const html = renderToStaticMarkup(React.createElement(MockModeBanner, { health }));
  assert.equal(html, "");
});

test("renders MOCK badge only for mock result rows", () => {
  const mockHtml = renderToStaticMarkup(React.createElement(MockBadge, { mockMode: true }));
  assert.match(mockHtml, /class="mock-badge"/);
  assert.ok(mockHtml.includes(">MOCK<"));

  const realHtml = renderToStaticMarkup(React.createElement(MockBadge, { mockMode: false }));
  assert.equal(realHtml, "");
});

test("App places banner at top and styles.css makes it full-width red", () => {
  const appSrc = fs.readFileSync(path.join(frontendDir, "src", "App.jsx"), "utf-8");
  const cssSrc = fs.readFileSync(path.join(frontendDir, "src", "styles.css"), "utf-8");

  const bannerIdx = appSrc.indexOf("<MockModeBanner health={health} />");
  const headerIdx = appSrc.indexOf('<header className="top-bar">');
  assert.ok(bannerIdx !== -1 && headerIdx !== -1 && bannerIdx < headerIdx);
  assert.ok(appSrc.includes("<MockBadge mockMode={row.mock_mode} />"));
  assert.match(cssSrc, /\.mock-banner\s*\{[\s\S]*inline-size:\s*100%[\s\S]*background:\s*#b91c1c/);
});

test("uses light GIS theme, hides native file box, and provides preview + clear", () => {
  const appSrc = fs.readFileSync(path.join(frontendDir, "src", "App.jsx"), "utf-8");
  const cssSrc = fs.readFileSync(path.join(frontendDir, "src", "styles.css"), "utf-8");

  assert.match(cssSrc, /color-scheme:\s*light;/);
  assert.match(cssSrc, /\.preview-thumb-frame\s*\{/);
  assert.ok(appSrc.includes('data-testid="image-preview-card"'));
  assert.ok(appSrc.includes("URL.createObjectURL(file)"));
  assert.ok(appSrc.includes("clearSelectedFile"));
  assert.match(appSrc, /id="aerial-file"[\s\S]*className="visually-hidden"/);
});
