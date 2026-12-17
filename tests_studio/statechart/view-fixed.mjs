export const title = "Dust3D Studio flows (target verified contract)";

export const colors = {
  Idle: "blue",
  Model: "purple",
  Blender: "teal",
};

export const state = (v) => {
  if (v.ui === "loading_model") return "Loading Dust 9B into VRAM";
  if (v.ui === "cancelling") return "Stopping GPU stream and joining worker";
  if (v.ui === "streaming") {
    if (v.queueEnded && v.streamFailed) return "Closing stream after generation error";
    if (v.queueEnded) return "Token stream complete, starting Blender";
    return "Streaming Sand3D tokens live";
  }
  if (v.ui === "building_glb") return "Compiling GLB in isolated Blender worker";
  if (v.workspace === "asset_ready") return "3D GLB + editable code ready";
  if (v.workspace === "code_only") return "Editable code ready after build error";
  return "Ready";
};

export const group = (v) => {
  if (v.ui === "loading_model" || v.ui === "streaming" || v.ui === "cancelling") return "Model";
  if (v.ui === "building_glb") return "Blender";
  return "Idle";
};

export const step = (action) => {
  switch (action) {
    case "StartGenerateCold":
      return "you click Generate 3D [cold or new precision]";
    case "StartGenerateWarm":
      return "you click Generate 3D [VRAM warm]";
    case "LoadModelOk":
      return "weights load into VRAM";
    case "LoadModelFail":
      return "weight load fails";
    case "StreamWorkerDone":
      return "Dust 9B finishes Sand3D program";
    case "StreamWorkerCrashClosed":
      return "model.generate throws and closes queue";
    case "HandOffToBlender":
      return "stream hands code to Blender worker";
    case "ReportStreamError":
      return "UI displays generation error and unlocks";
    case "BrowserCancelMidStream":
      return "browser cancels stream mid-generation";
    case "FinishCancelJoin":
      return "worker stops and releases GPU lock";
    case "StartRebuildEditedCode":
      return "you click Rebuild 3D from Edited Code";
    case "BlenderBuildOk":
      return "Blender exports valid GLB";
    case "BlenderBuildFail":
      return "policy or strict boolean fails";
    case "UnloadModel":
      return "you click Unload Model from VRAM";
    default:
      return action;
  }
};
