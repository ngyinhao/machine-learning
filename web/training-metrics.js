"use strict";

const trainingMetricWindow = 25;
const completed = (episode) => episode?.outcome === "delivered" || episode?.outcome === "returned";
const trainingReturnFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3, signDisplay: "exceptZero" });
const trainingCompletionFormat = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 0 });

function summarizeTrainingWindow(history, through = history.length) {
  const episodes = history.slice(Math.max(0, through - trainingMetricWindow), through);
  const count = episodes.length;
  if (!count) return { count, meanReturn: null, completion: null };

  const meanReturn = episodes.reduce((sum, episode) => sum + episode.reward, 0) / count;
  if (episodes.at(-1).released != null) {
    const released = episodes.reduce((sum, episode) => sum + episode.released, 0);
    const staged = episodes.reduce((sum, episode) => sum + episode.orders_completed, 0);
    return { count, meanReturn, completion: released ? staged / released : null };
  }
  return { count, meanReturn, completion: episodes.filter(completed).length / count };
}

function trainingCompletionLabel(environment) {
  return environment === "continuous_fulfillment" ? "Orders staged" : "Completion rate";
}

function trainingWindowLabel(count) {
  return `last ${count || trainingMetricWindow}`;
}

function formatTrainingReturn(value) {
  return value == null ? "—" : trainingReturnFormat.format(value);
}

function formatTrainingCompletion(value) {
  return value == null ? "—" : trainingCompletionFormat.format(value);
}
