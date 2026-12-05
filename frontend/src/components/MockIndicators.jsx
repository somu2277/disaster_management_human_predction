import React from "react";

export function isAnyServiceMockMode(health) {
  return Boolean(
    health?.mock_mode ||
      health?.services?.damage_service?.mock_mode ||
      health?.services?.survivor_service?.mock_mode
  );
}

export function MockModeBanner({ health }) {
  if (!isAnyServiceMockMode(health)) {
    return null;
  }
  return (
    <div role="alert" className="mock-banner" data-testid="mock-mode-banner">
      MOCK MODE: predictions are NOT from a trained model.
    </div>
  );
}

export function MockBadge({ mockMode }) {
  if (!mockMode) {
    return null;
  }
  return (
    <span
      className="mock-badge"
      data-testid="mock-row-badge"
      title="Result generated while MOCK_MODE=true"
    >
      MOCK
    </span>
  );
}
