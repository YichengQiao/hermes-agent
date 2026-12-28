// Rust only emits terminal events for a run it accepted. A rejected start
// (e.g. Retry before the previous task clears its running flag) has no
// manifest or failure event coming, so return control to the failure screen.
export async function requestStart(
  start: () => Promise<void>,
  onFailure: (message: string) => void
): Promise<void> {
  try {
    await start()
  } catch (error) {
    onFailure(error instanceof Error ? error.message : String(error))
  }
}
