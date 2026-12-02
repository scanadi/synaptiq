const scenarios = [
  { id: "s1", run: async () => { await helperScenario("s1"); } },
  { id: "s2", run: async () => { await helperScenario("s2"); } },
];

async function helperScenario(id: string) {
  return id;
}

export async function main(id: string) {
  const scenario = scenarios.find((s) => s.id === id);
  await scenario?.run();
}
