---- MODULE Dust3DFixed ----
VARIABLES ui, modelState, workspace, lockHeld, workerActive, queueEnded, streamFailed
vars == <<ui, modelState, workspace, lockHeld, workerActive, queueEnded, streamFailed>>

TypeOK ==
  /\ ui \in {"idle", "loading_model", "streaming", "cancelling", "building_glb"}
  /\ modelState \in {"unloaded", "loaded"}
  /\ workspace \in {"empty", "code_only", "asset_ready"}
  /\ lockHeld \in BOOLEAN
  /\ workerActive \in BOOLEAN
  /\ queueEnded \in BOOLEAN
  /\ streamFailed \in BOOLEAN

Init ==
  /\ ui = "idle"
  /\ modelState = "unloaded"
  /\ workspace = "empty"
  /\ lockHeld = FALSE
  /\ workerActive = FALSE
  /\ queueEnded = FALSE
  /\ streamFailed = FALSE

StartGenerateCold ==
  /\ ui = "idle"
  /\ ~lockHeld
  /\ ui' = "loading_model"
  /\ lockHeld' = TRUE
  /\ streamFailed' = FALSE
  /\ UNCHANGED <<modelState, workspace, workerActive, queueEnded>>

StartGenerateWarm ==
  /\ ui = "idle"
  /\ ~lockHeld
  /\ modelState = "loaded"
  /\ ui' = "streaming"
  /\ lockHeld' = TRUE
  /\ workerActive' = TRUE
  /\ queueEnded' = FALSE
  /\ streamFailed' = FALSE
  /\ UNCHANGED <<modelState, workspace>>

LoadModelOk ==
  /\ ui = "loading_model"
  /\ modelState' = "loaded"
  /\ ui' = "streaming"
  /\ workerActive' = TRUE
  /\ queueEnded' = FALSE
  /\ UNCHANGED <<workspace, lockHeld, streamFailed>>

LoadModelFail ==
  /\ ui = "loading_model"
  /\ ui' = "idle"
  /\ modelState' = "unloaded"
  /\ lockHeld' = FALSE
  /\ UNCHANGED <<workspace, workerActive, queueEnded, streamFailed>>

StreamWorkerDone ==
  /\ ui = "streaming"
  /\ workerActive
  /\ workerActive' = FALSE
  /\ queueEnded' = TRUE
  /\ UNCHANGED <<ui, modelState, workspace, lockHeld, streamFailed>>

\* Fix 1: _worker's finally block always closes streamer queue even when model.generate raises.
StreamWorkerCrashClosed ==
  /\ ui = "streaming"
  /\ workerActive
  /\ workerActive' = FALSE
  /\ queueEnded' = TRUE
  /\ streamFailed' = TRUE
  /\ UNCHANGED <<ui, modelState, workspace, lockHeld>>

HandOffToBlender ==
  /\ ui = "streaming"
  /\ ~workerActive
  /\ queueEnded
  /\ ~streamFailed
  /\ ui' = "building_glb"
  /\ lockHeld' = FALSE
  /\ queueEnded' = FALSE
  /\ workspace' = "code_only"
  /\ UNCHANGED <<modelState, workerActive, streamFailed>>

ReportStreamError ==
  /\ ui = "streaming"
  /\ ~workerActive
  /\ queueEnded
  /\ streamFailed
  /\ ui' = "idle"
  /\ lockHeld' = FALSE
  /\ queueEnded' = FALSE
  /\ streamFailed' = FALSE
  /\ UNCHANGED <<modelState, workspace, workerActive>>

\* Fix 2: Generator finally sets StoppingCriteria event and joins worker BEFORE releasing self._lock.
BrowserCancelMidStream ==
  /\ ui = "streaming"
  /\ workerActive
  /\ ui' = "cancelling"
  /\ UNCHANGED <<modelState, workspace, lockHeld, workerActive, queueEnded, streamFailed>>

FinishCancelJoin ==
  /\ ui = "cancelling"
  /\ ui' = "idle"
  /\ workerActive' = FALSE
  /\ queueEnded' = FALSE
  /\ lockHeld' = FALSE
  /\ streamFailed' = FALSE
  /\ UNCHANGED <<modelState, workspace>>

StartRebuildEditedCode ==
  /\ ui = "idle"
  /\ workspace \in {"code_only", "asset_ready"}
  /\ ui' = "building_glb"
  /\ UNCHANGED <<modelState, workspace, lockHeld, workerActive, queueEnded, streamFailed>>

BlenderBuildOk ==
  /\ ui = "building_glb"
  /\ ui' = "idle"
  /\ workspace' = "asset_ready"
  /\ UNCHANGED <<modelState, lockHeld, workerActive, queueEnded, streamFailed>>

BlenderBuildFail ==
  /\ ui = "building_glb"
  /\ ui' = "idle"
  /\ workspace' = "code_only"
  /\ UNCHANGED <<modelState, lockHeld, workerActive, queueEnded, streamFailed>>

UnloadModel ==
  /\ ui = "idle"
  /\ ~lockHeld
  /\ modelState = "loaded"
  /\ modelState' = "unloaded"
  /\ UNCHANGED <<ui, workspace, lockHeld, workerActive, queueEnded, streamFailed>>

Next ==
  \/ StartGenerateCold
  \/ StartGenerateWarm
  \/ LoadModelOk
  \/ LoadModelFail
  \/ StreamWorkerDone
  \/ StreamWorkerCrashClosed
  \/ HandOffToBlender
  \/ ReportStreamError
  \/ BrowserCancelMidStream
  \/ FinishCancelJoin
  \/ StartRebuildEditedCode
  \/ BlenderBuildOk
  \/ BlenderBuildFail
  \/ UnloadModel

Spec == Init /\ [][Next]_vars

NoStreamHang ==
  ~(ui = "streaming" /\ ~workerActive /\ ~queueEnded)

NoOrphanGpuWorker ==
  workerActive => lockHeld

NoUnloadDuringWorker ==
  ~(workerActive /\ modelState = "unloaded")
====
