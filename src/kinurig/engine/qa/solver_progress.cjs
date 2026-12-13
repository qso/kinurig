// A completed native settlement window counts as forward progress for the Python watchdog.
const fs = require('node:fs');
const file = process.env.LIVE2D_QA_PROGRESS_FILE;
module.exports = file ? () => fs.appendFileSync(file, '.') : () => {};
