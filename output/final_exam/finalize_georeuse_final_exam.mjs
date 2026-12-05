import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const SKILL_DIR = '/home/satyam/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
process.env.RUNTIME_NODE_MODULES = '/home/satyam/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const workspaceDir = '/home/satyam/Documents/AI.703/output';
const stagingDir = path.join(workspaceDir, '.codex-finalizer');
const candidatePath = path.join(workspaceDir, 'final_exam', 'GeoReuse_VLA_Final_Exam_Presentation_draft.pptx');
const finalPath = path.join(workspaceDir, 'final_exam', 'GeoReuse_VLA_Final_Exam_Presentation.pptx');

const { finalizePresentation } = await import(pathToFileURL(path.join(SKILL_DIR, 'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(stagingDir, { recursive: true });
const result = await finalizePresentation({
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: '/home/satyam/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
  integrityValidatorPath: path.join(SKILL_DIR, 'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(SKILL_DIR, 'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-bullet-geometry', '--validate-heading-fit', '--require-native-table-slide', '9'],
  explicitTotalSlideCount: 13,
  requiredNativeTableOwnerSlides: [9],
  fontPolicy: { basis: 'design', families: ['Aptos', 'Aptos Display'] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, 'GeoReuse_VLA_Final_Exam_Presentation_v6.validation.json'),
});
console.log(JSON.stringify(result, null, 2));
