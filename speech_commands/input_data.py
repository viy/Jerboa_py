# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Model definitions for simple speech recognition.

"""
import hashlib
import math
import os.path
import random
import re
import sys
import tarfile

import numpy as np
import urllib
import tensorflow as tf

from tensorflow.python.ops import gen_audio_ops as audio_ops
from tensorflow.python.ops import io_ops
from tensorflow.python.platform import gfile
from tensorflow.python.util import compat

tf.compat.v1.disable_eager_execution()
CACHE = {}

# If it's available, load the specialized feature generator. If this doesn't
# work, try building with bazel instead of running the Python script directly.
try:
  from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op as frontend_op  # pylint:disable=g-import-not-at-top
except ImportError:
  frontend_op = None

# Import audio preprocessor for local spectrogram generation
# Import is deferred to avoid circular dependencies
from pathlib import Path
audio_preprocessor_module = None
AUDIO_PREPROCESSOR_AVAILABLE = False

def _lazy_import_audio_preprocessor():
  """Lazily import audio preprocessor to avoid circular imports"""
  global audio_preprocessor_module, AUDIO_PREPROCESSOR_AVAILABLE
  if audio_preprocessor_module is not None:
    return audio_preprocessor_module

  try:
    # Add parent directory to path to import main.py
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
      sys.path.insert(0, parent_dir)

    # Import main module
    import importlib.util
    main_path = os.path.join(parent_dir, "main.py")
    spec = importlib.util.spec_from_file_location("main_audio_preprocessor", main_path)
    audio_preprocessor_module = importlib.util.module_from_spec(spec)
    sys.modules['main_audio_preprocessor'] = audio_preprocessor_module
    spec.loader.exec_module(audio_preprocessor_module)

    AUDIO_PREPROCESSOR_AVAILABLE = True
    return audio_preprocessor_module
  except Exception as e:
    tf.compat.v1.logging.error(
        f'Could not import AudioPreprocessor from main.py: {str(e)}')
    import traceback
    traceback.print_exc()
    AUDIO_PREPROCESSOR_AVAILABLE = False
    return None

MAX_NUM_WAVS_PER_CLASS = 2**27 - 1  # ~134M
SILENCE_LABEL = '_silence_'
SILENCE_INDEX = 0
UNKNOWN_WORD_LABEL = '_unknown_'
UNKNOWN_WORD_INDEX = 1
BACKGROUND_NOISE_DIR_NAME = '_background_noise_'
RANDOM_SEED = 59185

_FEATURES_SHAPE = (49, 40)

# Cache for AudioPreprocessor instance to avoid recreating GPU devices
_AUDIO_PREPROCESSOR_CACHE = None

# Cache for audio loading session to avoid recreating GPU devices
_AUDIO_LOADER_SESSION_CACHE = None
_AUDIO_LOADER_GRAPH_CACHE = None
_AUDIO_LOADER_OPS_CACHE = None


def _get_or_create_audio_loader():
  """
  Get or create a cached TensorFlow session for audio loading.

  This caches the TensorFlow session and graph to avoid recreating GPU devices
  for each audio file load, which significantly improves performance.

  Returns:
      Tuple of (session, file_placeholder, samples_op, sample_rate_op)
  """
  global _AUDIO_LOADER_SESSION_CACHE, _AUDIO_LOADER_GRAPH_CACHE, _AUDIO_LOADER_OPS_CACHE

  if _AUDIO_LOADER_SESSION_CACHE is None:
    _AUDIO_LOADER_GRAPH_CACHE = tf.Graph()
    with _AUDIO_LOADER_GRAPH_CACHE.as_default():
      file_placeholder = tf.compat.v1.placeholder(tf.string, [])
      file_data = tf.io.read_file(file_placeholder)
      samples_decoded, sample_rate_decoded = tf.audio.decode_wav(file_data, desired_channels=1)
      _AUDIO_LOADER_OPS_CACHE = (file_placeholder, samples_decoded, sample_rate_decoded)

    _AUDIO_LOADER_SESSION_CACHE = tf.compat.v1.Session(graph=_AUDIO_LOADER_GRAPH_CACHE)

  return (_AUDIO_LOADER_SESSION_CACHE,
          _AUDIO_LOADER_OPS_CACHE[0],
          _AUDIO_LOADER_OPS_CACHE[1],
          _AUDIO_LOADER_OPS_CACHE[2])


def _get_or_create_audio_preprocessor():
  """
  Get or create a cached AudioPreprocessor instance.

  This caches the AudioPreprocessor to avoid recreating GPU devices
  and TFLM interpreter for each audio chunk, which significantly
  improves performance during spectrogram generation.

  Returns:
      AudioPreprocessor instance
  """
  global _AUDIO_PREPROCESSOR_CACHE

  if _AUDIO_PREPROCESSOR_CACHE is None:
    audio_preprocessor_module = _lazy_import_audio_preprocessor()
    if audio_preprocessor_module is None:
      raise RuntimeError(
          "AudioPreprocessor from main.py is not available. "
          "Make sure main.py is in the parent directory and tflite_micro is properly installed.")

    # Create AudioPreprocessor instance with int8 output to match training
    feature_params = audio_preprocessor_module.FeatureParams(use_float_output=False)
    _AUDIO_PREPROCESSOR_CACHE = audio_preprocessor_module.AudioPreprocessor(feature_params)

  return _AUDIO_PREPROCESSOR_CACHE


# Global counter for tracking processed files
_PROCESSED_FILES_COUNT = 0
_LAST_LOG_TIME = 0
_LOG_INTERVAL = 2.0  # Log every 2 seconds
_TOTAL_FILES_TO_PROCESS = 0  # Will be set based on training configuration

def generate_features_locally(sample_path, time_shift_padding, time_shift_offset, desired_samples):
  """
  Generate audio features locally using AudioPreprocessor from main.py

  Args:
      sample_path: Path to the audio WAV file
      time_shift_padding: Padding configuration for time shifting
      time_shift_offset: Offset for time shifting
      desired_samples: Number of desired audio samples

  Returns:
      np.ndarray: Flattened feature array with shape (1960,) = 49 * 40
  """
  global _PROCESSED_FILES_COUNT, _LAST_LOG_TIME
  import time

  # Get cached AudioPreprocessor instance to avoid recreating GPU devices
  audio_pp = _get_or_create_audio_preprocessor()

  # Get feature params from cached preprocessor
  feature_params = audio_pp.params

  # Log file processing progress
  _PROCESSED_FILES_COUNT += 1
  current_time = time.time()
  should_log = current_time - _LAST_LOG_TIME >= _LOG_INTERVAL
  if should_log:
    filename = os.path.basename(str(sample_path))
    tf.compat.v1.logging.info(
        f'Processing audio file #{_PROCESSED_FILES_COUNT}: {filename}')
    _LAST_LOG_TIME = current_time

  # Load audio sample using cached session to avoid recreating GPU devices
  load_sess, file_placeholder, samples_op, sample_rate_op = _get_or_create_audio_loader()
  samples_float, sample_rate_val = load_sess.run(
      [samples_op, sample_rate_op],
      feed_dict={file_placeholder: str(sample_path)})

  # Convert to INT16 format expected by AudioPreprocessor
  max_value = np.iinfo(np.int16).max
  min_value = np.iinfo(np.int16).min
  samples_int16 = (samples_float * (-min_value)).astype(np.int16)
  samples_int16 = samples_int16.flatten()  # Flatten to 1D array

  # Prepare feature array  if feature_params.use_float_output:
  dtype = np.float32

  features = np.zeros(_FEATURES_SHAPE, dtype=dtype)

  # Calculate window parameters
  window_size = int(feature_params.window_size_ms *
                    feature_params.sample_rate / 1000)
  window_stride = int(feature_params.window_stride_ms *
                      feature_params.sample_rate / 1000)

  # Apply time shifting using numpy
  # Reshape for padding
  samples_reshaped = samples_int16.reshape((len(samples_int16), 1))

  # Apply padding
  samples_padded = np.pad(samples_reshaped, time_shift_padding, mode='constant')

  # Apply slicing
  time_shift_start = time_shift_offset[0]
  samples_np = samples_padded[time_shift_start:time_shift_start + desired_samples, 0]

  # Generate features frame by frame using TFLM interpreter directly
  # Initialize TFLM interpreter
  if audio_pp._tflm_interpreter is None:
    tf.compat.v1.logging.info('[INFO] Creating TFLM interpreter (first time only)...')
    model = audio_pp._get_model()
    from tflite_micro.python.tflite_micro import runtime
    audio_pp._tflm_interpreter = runtime.Interpreter.from_bytes(model)
    tf.compat.v1.logging.info('[INFO] TFLM interpreter created successfully')

  # Reset audio preprocessor noise estimates
  audio_pp.reset_tflm()

  start_index = 0
  frame_number = 0
  end_index = start_index + window_size

  total_frames = (len(samples_np) - window_size) // window_stride + 1
  import sys
  if should_log:
    if _TOTAL_FILES_TO_PROCESS > 0:
      remaining = _TOTAL_FILES_TO_PROCESS - _PROCESSED_FILES_COUNT
      progress_pct = (_PROCESSED_FILES_COUNT / _TOTAL_FILES_TO_PROCESS) * 100
      sys.stderr.write(f'[Progress] Processing {total_frames} frames for audio file #{_PROCESSED_FILES_COUNT}/{_TOTAL_FILES_TO_PROCESS} ({progress_pct:.1f}%, {remaining} remaining)\n')
    else:
      sys.stderr.write(f'[Progress] Processing {total_frames} frames for audio file #{_PROCESSED_FILES_COUNT}...\n')

  tf.compat.v1.logging.info(f'[DEBUG] About to enter while loop: end_index={end_index}, len(samples_np)={len(samples_np)}, total_frames={total_frames}')

  while end_index <= len(samples_np):
    # Extract frame as INT16 (the model expects INT16 input)
    frame = samples_np[start_index:end_index].astype(np.int16)
    frame_reshaped = frame.reshape(1, -1)

    # Use TFLM interpreter directly with numpy array
    audio_pp._tflm_interpreter.set_input(frame_reshaped, 0)
    audio_pp._tflm_interpreter.invoke()
    result = audio_pp._tflm_interpreter.get_output(0)

    # Result is already a numpy array
    features[frame_number] = result.flatten()

    start_index += window_stride
    end_index += window_stride
    frame_number += 1

  tf.compat.v1.logging.info(f'[DEBUG] Exited while loop: frame_number={frame_number}, expected={total_frames}')

  # Log feature statistics if this file should be logged
  flattened_features = features.flatten()
  filename = os.path.basename(str(sample_path))
  tf.compat.v1.logging.info(
        f'  Generated features for {filename}: '
        f'shape={features.shape}, dtype={features.dtype}, '
        f'min={np.min(flattened_features)}, max={np.max(flattened_features)}, '
        f'mean={np.mean(flattened_features):.2f}, std={np.std(flattened_features):.2f}')

  return flattened_features


def prepare_words_list(wanted_words):
  """Prepends common tokens to the custom word list.

  Args:
    wanted_words: List of strings containing the custom words.

  Returns:
    List with the standard silence and unknown tokens added.
  """
  return [SILENCE_LABEL, UNKNOWN_WORD_LABEL] + wanted_words


def which_set(filename, validation_percentage, testing_percentage):
  """Determines which data partition the file should belong to.

  We want to keep files in the same training, validation, or testing sets even
  if new ones are added over time. This makes it less likely that testing
  samples will accidentally be reused in training when long runs are restarted
  for example. To keep this stability, a hash of the filename is taken and used
  to determine which set it should belong to. This determination only depends on
  the name and the set proportions, so it won't change as other files are added.

  It's also useful to associate particular files as related (for example words
  spoken by the same person), so anything after '_nohash_' in a filename is
  ignored for set determination. This ensures that 'bobby_nohash_0.wav' and
  'bobby_nohash_1.wav' are always in the same set, for example.

  Args:
    filename: File path of the data sample.
    validation_percentage: How much of the data set to use for validation.
    testing_percentage: How much of the data set to use for testing.

  Returns:
    String, one of 'training', 'validation', or 'testing'.
  """
  base_name = os.path.basename(filename)
  # We want to ignore anything after '_nohash_' in the file name when
  # deciding which set to put a wav in, so the data set creator has a way of
  # grouping wavs that are close variations of each other.
  hash_name = re.sub(r'_nohash_.*$', '', base_name)
  # This looks a bit magical, but we need to decide whether this file should
  # go into the training, testing, or validation sets, and we want to keep
  # existing files in the same set even if more files are subsequently
  # added.
  # To do that, we need a stable way of deciding based on just the file name
  # itself, so we do a hash of that and then use that to generate a
  # probability value that we use to assign it.
  hash_name_hashed = hashlib.sha1(compat.as_bytes(hash_name)).hexdigest()
  percentage_hash = ((int(hash_name_hashed, 16) %
                      (MAX_NUM_WAVS_PER_CLASS + 1)) *
                     (100.0 / MAX_NUM_WAVS_PER_CLASS))
  if percentage_hash < validation_percentage:
    result = 'validation'
  elif percentage_hash < (testing_percentage + validation_percentage):
    result = 'testing'
  else:
    result = 'training'
  return result


def load_wav_file(filename):
  """Loads an audio file and returns a float PCM-encoded array of samples.

  Args:
    filename: Path to the .wav file to load.

  Returns:
    Numpy array holding the sample data as floats between -1.0 and 1.0.
  """
  with tf.compat.v1.Session(graph=tf.Graph()) as sess:
    wav_filename_placeholder = tf.compat.v1.placeholder(tf.string, [])
    wav_loader = io_ops.read_file(wav_filename_placeholder)
    wav_decoder = tf.audio.decode_wav(wav_loader, desired_channels=1)
    return sess.run(
        wav_decoder,
        feed_dict={wav_filename_placeholder: filename}).audio.flatten()


def save_wav_file(filename, wav_data, sample_rate):
  """Saves audio sample data to a .wav audio file.

  Args:
    filename: Path to save the file to.
    wav_data: 2D array of float PCM-encoded audio data.
    sample_rate: Samples per second to encode in the file.
  """
  with tf.compat.v1.Session(graph=tf.Graph()) as sess:
    wav_filename_placeholder = tf.compat.v1.placeholder(tf.string, [])
    sample_rate_placeholder = tf.compat.v1.placeholder(tf.int32, [])
    wav_data_placeholder = tf.compat.v1.placeholder(tf.float32, [None, 1])
    wav_encoder = tf.audio.encode_wav(wav_data_placeholder,
                                      sample_rate_placeholder)
    wav_saver = io_ops.write_file(wav_filename_placeholder, wav_encoder)
    sess.run(
        wav_saver,
        feed_dict={
            wav_filename_placeholder: filename,
            sample_rate_placeholder: sample_rate,
            wav_data_placeholder: np.reshape(wav_data, (-1, 1))
        })


def get_features_range(model_settings):
  """Returns the expected min/max for generated features.

  Args:
    model_settings: Information about the current model being trained.

  Returns:
    Min/max float pair holding the range of features.

  Raises:
    Exception: If preprocessing mode isn't recognized.
  """
  # TODO(petewarden): These values have been derived from the observed ranges
  # of spectrogram and MFCC inputs. If the preprocessing pipeline changes,
  # they may need to be updated.
  if model_settings['preprocess'] == 'average':
    features_min = 0.0
    features_max = 127.5
  elif model_settings['preprocess'] == 'mfcc':
    features_min = -247.0
    features_max = 30.0
  elif model_settings['preprocess'] == 'micro':
    features_min = 0.0
    features_max = 26.0
  else:
    raise Exception('Unknown preprocess mode "%s" (should be "mfcc",'
                    ' "average", or "micro")' % (model_settings['preprocess']))
  return features_min, features_max


class AudioProcessor(object):
  """Handles loading, partitioning, and preparing audio training data."""

  def __init__(self, data_url, data_dir, silence_percentage, unknown_percentage,
               wanted_words, validation_percentage, testing_percentage,
               model_settings, summaries_dir):
    if data_dir:
      self.data_dir = data_dir
      self.maybe_download_and_extract_dataset(data_url, data_dir)
      self.prepare_data_index(silence_percentage, unknown_percentage,
                              wanted_words, validation_percentage,
                              testing_percentage)
      self.prepare_background_data()
    self.prepare_processing_graph(model_settings, summaries_dir)

  def maybe_download_and_extract_dataset(self, data_url, dest_directory):
    """Download and extract data set tar file.

    If the data set we're using doesn't already exist, this function
    downloads it from the TensorFlow.org website and unpacks it into a
    directory.
    If the data_url is none, don't download anything and expect the data
    directory to contain the correct files already.

    Args:
      data_url: Web location of the tar file containing the data set.
      dest_directory: File path to extract data to.
    """
    # Download disabled - using local dataset only
    if not data_url:
      return

    # Skip download even if URL is provided
    tf.compat.v1.logging.info(
        'Skipping download - using local dataset in {0}'.format(dest_directory))
    return

    # Original download code commented out
    # if not gfile.Exists(dest_directory):
    #   os.makedirs(dest_directory)
    # filename = data_url.split('/')[-1]
    # filepath = os.path.join(dest_directory, filename)
    # if not gfile.Exists(filepath):
    #
    #   def _progress(count, block_size, total_size):
    #     sys.stdout.write(
    #         '\r>> Downloading %s %.1f%%' %
    #         (filename, float(count * block_size) / float(total_size) * 100.0))
    #     sys.stdout.flush()
    #
    #   try:
    #     filepath, _ = urllib.request.urlretrieve(data_url, filepath, _progress)
    #   except:
    #     tf.compat.v1.logging.error(
    #         'Failed to download URL: {0} to folder: {1}. Please make sure you '
    #         'have enough free space and an internet connection'.format(
    #             data_url, filepath))
    #     raise
    #   print()
    #   statinfo = os.stat(filepath)
    #   tf.compat.v1.logging.info(
    #       'Successfully downloaded {0} ({1} bytes)'.format(
    #           filename, statinfo.st_size))
    #   tarfile.open(filepath, 'r:gz').extractall(dest_directory)

  def prepare_data_index(self, silence_percentage, unknown_percentage,
                         wanted_words, validation_percentage,
                         testing_percentage):
    """Prepares a list of the samples organized by set and label.

    The training loop needs a list of all the available data, organized by
    which partition it should belong to, and with ground truth labels attached.
    This function analyzes the folders below the `data_dir`, figures out the
    right
    labels for each file based on the name of the subdirectory it belongs to,
    and uses a stable hash to assign it to a data set partition.

    Args:
      silence_percentage: How much of the resulting data should be background.
      unknown_percentage: How much should be audio outside the wanted classes.
      wanted_words: Labels of the classes we want to be able to recognize.
      validation_percentage: How much of the data set to use for validation.
      testing_percentage: How much of the data set to use for testing.

    Returns:
      Dictionary containing a list of file information for each set partition,
      and a lookup map for each class to determine its numeric index.

    Raises:
      Exception: If expected files are not found.
    """
    # Make sure the shuffling and picking of unknowns is deterministic.
    random.seed(RANDOM_SEED)
    wanted_words_index = {}
    for index, wanted_word in enumerate(wanted_words):
      wanted_words_index[wanted_word] = index + 2
    self.data_index = {'validation': [], 'testing': [], 'training': []}
    unknown_index = {'validation': [], 'testing': [], 'training': []}
    all_words = {}
    # Look through all the subfolders to find audio samples
    search_path = os.path.join(self.data_dir, '*', '*.wav')
    for wav_path in gfile.Glob(search_path):
      _, word = os.path.split(os.path.dirname(wav_path))
      word = word.lower()
      # Treat the '_background_noise_' folder as a special case, since we expect
      # it to contain long audio samples we mix in to improve training.
      if word == BACKGROUND_NOISE_DIR_NAME:
        continue
      all_words[word] = True
      set_index = which_set(wav_path, validation_percentage, testing_percentage)
      # If it's a known class, store its detail, otherwise add it to the list
      # we'll use to train the unknown label.
      if word in wanted_words_index:
        self.data_index[set_index].append({'label': word, 'file': wav_path})
      else:
        unknown_index[set_index].append({'label': word, 'file': wav_path})
    if not all_words:
      raise Exception('No .wavs found at ' + search_path)
    for index, wanted_word in enumerate(wanted_words):
      if wanted_word not in all_words:
        raise Exception('Expected to find ' + wanted_word +
                        ' in labels but only found ' +
                        ', '.join(all_words.keys()))
    # We need an arbitrary file to load as the input for the silence samples.
    # It's multiplied by zero later, so the content doesn't matter.
    silence_wav_path = self.data_index['training'][0]['file']
    for set_index in ['validation', 'testing', 'training']:
      set_size = len(self.data_index[set_index])
      silence_size = int(math.ceil(set_size * silence_percentage / 100))
      for _ in range(silence_size):
        self.data_index[set_index].append({
            'label': SILENCE_LABEL,
            'file': silence_wav_path
        })
      # Pick some unknowns to add to each partition of the data set.
      random.shuffle(unknown_index[set_index])
      unknown_size = int(math.ceil(set_size * unknown_percentage / 100))
      self.data_index[set_index].extend(unknown_index[set_index][:unknown_size])
    # Make sure the ordering is random.
    for set_index in ['validation', 'testing', 'training']:
      random.shuffle(self.data_index[set_index])
    # Prepare the rest of the result data structure.
    self.words_list = prepare_words_list(wanted_words)
    self.word_to_index = {}
    for word in all_words:
      if word in wanted_words_index:
        self.word_to_index[word] = wanted_words_index[word]
      else:
        self.word_to_index[word] = UNKNOWN_WORD_INDEX
    self.word_to_index[SILENCE_LABEL] = SILENCE_INDEX

  def prepare_background_data(self):
    """Searches a folder for background noise audio, and loads it into memory.

    It's expected that the background audio samples will be in a subdirectory
    named '_background_noise_' inside the 'data_dir' folder, as .wavs that match
    the sample rate of the training data, but can be much longer in duration.

    If the '_background_noise_' folder doesn't exist at all, this isn't an
    error, it's just taken to mean that no background noise augmentation should
    be used. If the folder does exist, but it's empty, that's treated as an
    error.

    Returns:
      List of raw PCM-encoded audio samples of background noise.

    Raises:
      Exception: If files aren't found in the folder.
    """
    self.background_data = []
    background_dir = os.path.join(self.data_dir, BACKGROUND_NOISE_DIR_NAME)
    if not gfile.Exists(background_dir):
      return self.background_data
    with tf.compat.v1.Session(graph=tf.Graph()) as sess:
      wav_filename_placeholder = tf.compat.v1.placeholder(tf.string, [])
      wav_loader = io_ops.read_file(wav_filename_placeholder)
      wav_decoder = tf.audio.decode_wav(wav_loader, desired_channels=1)
      search_path = os.path.join(self.data_dir, BACKGROUND_NOISE_DIR_NAME,
                                 '*.wav')
      for wav_path in gfile.Glob(search_path):
        wav_data = sess.run(
            wav_decoder,
            feed_dict={wav_filename_placeholder: wav_path}).audio.flatten()
        self.background_data.append(wav_data)
      if not self.background_data:
        raise Exception('No background wav files were found in ' + search_path)

  def prepare_processing_graph(self, model_settings, summaries_dir):
    """Builds a TensorFlow graph to apply the input distortions.

    Creates a graph that loads a WAVE file, decodes it, scales the volume,
    shifts it in time, adds in background noise, calculates a spectrogram, and
    then builds an MFCC fingerprint from that.

    This must be called with an active TensorFlow session running, and it
    creates multiple placeholder inputs, and one output:

      - wav_filename_placeholder_: Filename of the WAV to load.
      - foreground_volume_placeholder_: How loud the main clip should be.
      - time_shift_padding_placeholder_: Where to pad the clip.
      - time_shift_offset_placeholder_: How much to move the clip in time.
      - background_data_placeholder_: PCM sample data for background noise.
      - background_volume_placeholder_: Loudness of mixed-in background.
      - output_: Output 2D fingerprint of processed audio.

    Args:
      model_settings: Information about the current model being trained.
      summaries_dir: Path to save training summary information to.

    Raises:
      ValueError: If the preprocessing mode isn't recognized.
      Exception: If the preprocessor wasn't compiled in.
    """
    with tf.compat.v1.get_default_graph().name_scope('data'):
      self.background_volume_placeholder_ = tf.compat.v1.placeholder(
          tf.float32, [], name='background_volume')
      desired_samples = model_settings['desired_samples']
      self.background_data_placeholder_ = tf.compat.v1.placeholder(
          tf.float32, [desired_samples, 1], name='background_data')
      self.time_shift_offset_placeholder_ = tf.compat.v1.placeholder(
          tf.int32, [2], name='time_shift_offset')
      self.wav_filename_placeholder_ = tf.compat.v1.placeholder(
          tf.string, [], name='wav_filename')
      wav_loader = io_ops.read_file(self.wav_filename_placeholder_)
      wav_decoder = tf.audio.decode_wav(
          wav_loader, desired_channels=1, desired_samples=desired_samples)
      # Allow the audio sample's volume to be adjusted.
      self.foreground_volume_placeholder_ = tf.compat.v1.placeholder(
          tf.float32, [], name='foreground_volume')
      scaled_foreground = tf.multiply(wav_decoder.audio,
                                      self.foreground_volume_placeholder_)
      # Shift the sample's start position, and pad any gaps with zeros.
      self.time_shift_padding_placeholder_ = tf.compat.v1.placeholder(
          tf.int32, [2, 2], name='time_shift_padding')
      padded_foreground = tf.pad(
          tensor=scaled_foreground,
          paddings=self.time_shift_padding_placeholder_,
          mode='CONSTANT')
      sliced_foreground = tf.slice(padded_foreground,
                                   self.time_shift_offset_placeholder_,
                                   [desired_samples, -1])
      # Mix in background noise.

      background_mul = tf.multiply(self.background_data_placeholder_,
                                   self.background_volume_placeholder_)
      background_add = tf.add(background_mul, sliced_foreground)
      background_clamp = tf.clip_by_value(background_add, -1.0, 1.0)
      # Run the spectrogram and MFCC ops to get a 2D 'fingerprint' of the audio.

      spectrogram = audio_ops.audio_spectrogram(
          background_clamp,
          window_size=model_settings['window_size_samples'],
          stride=model_settings['window_stride_samples'],
          magnitude_squared=True)
      tf.compat.v1.summary.image(
          'spectrogram', tf.expand_dims(spectrogram, -1), max_outputs=1)
      # The number of buckets in each FFT row in the spectrogram will depend on
      # how many input samples there are in each window. This can be quite
      # large, with a 160 sample window producing 127 buckets for example. We
      # don't need this level of detail for classification, so we often want to
      # shrink them down to produce a smaller result. That's what this section
      # implements. One method is to use average pooling to merge adjacent
      # buckets, but a more sophisticated approach is to apply the MFCC
      # algorithm to shrink the representation.
      if model_settings['preprocess'] == 'average':
        self.output_ = tf.nn.pool(
            input=tf.expand_dims(spectrogram, -1),
            window_shape=[1, model_settings['average_window_width']],
            strides=[1, model_settings['average_window_width']],
            pooling_type='AVG',
            padding='SAME')
        tf.compat.v1.summary.image('shrunk_spectrogram',
                                   self.output_,
                                   max_outputs=1)
      elif model_settings['preprocess'] == 'mfcc':
        self.output_ = audio_ops.mfcc(
            spectrogram,
            wav_decoder.sample_rate,
            dct_coefficient_count=model_settings['fingerprint_width'])
        tf.compat.v1.summary.image(
            'mfcc', tf.expand_dims(self.output_, -1), max_outputs=1)
      elif model_settings['preprocess'] == 'micro':
        if not frontend_op:
          raise Exception(
              'Micro frontend op is currently not available when running'
              ' TensorFlow directly from Python, you need to build and run'
              ' through Bazel')
        sample_rate = model_settings['sample_rate']
        window_size_ms = (model_settings['window_size_samples'] *
                          1000) / sample_rate
        window_step_ms = (model_settings['window_stride_samples'] *
                          1000) / sample_rate
        int16_input = tf.cast(tf.multiply(background_clamp, 32768), tf.int16)
        micro_frontend = frontend_op.audio_microfrontend(
            int16_input,
            sample_rate=sample_rate,
            window_size=window_size_ms,
            window_step=window_step_ms,
            num_channels=model_settings['fingerprint_width'],
            out_scale=1,
            out_type=tf.float32)
        self.output_ = tf.multiply(micro_frontend, (10.0 / 256.0))
        tf.compat.v1.summary.image(
            'micro',
            tf.expand_dims(tf.expand_dims(self.output_, -1), 0),
            max_outputs=1)
      else:
        raise ValueError('Unknown preprocess mode "%s" (should be "mfcc", '
                         ' "average", or "micro")' %
                         (model_settings['preprocess']))

      # Merge all the summaries and write them out to /tmp/retrain_logs (by
      # default)
      self.merged_summaries_ = tf.compat.v1.summary.merge_all(scope='data')
      if summaries_dir:
        self.summary_writer_ = tf.compat.v1.summary.FileWriter(
            summaries_dir + '/data', tf.compat.v1.get_default_graph())

  def set_size(self, mode):
    """Calculates the number of samples in the dataset partition.

    Args:
      mode: Which partition, must be 'training', 'validation', or 'testing'.

    Returns:
      Number of samples in the partition.
    """
    return len(self.data_index[mode])

  def get_data(self, how_many, offset, model_settings, background_frequency,
               background_volume_range, time_shift, mode, sess, sample=None):
    """Gather samples from the data set, applying transformations as needed.

    When the mode is 'training', a random selection of samples will be returned,
    otherwise the first N clips in the partition will be used. This ensures that
    validation always uses the same samples, reducing noise in the metrics.

    Args:
      how_many: Desired number of samples to return. -1 means the entire
        contents of this partition.
      offset: Where to start when fetching deterministically.
      model_settings: Information about the current model being trained.
      background_frequency: How many clips will have background noise, 0.0 to
        1.0.
      background_volume_range: How loud the background noise will be.
      time_shift: How much to randomly shift the clips by in time.
      mode: Which partition to use, must be 'training', 'validation', or
        'testing'.
      sess: TensorFlow session that was active when processor was created.

    Returns:
      List of sample data for the transformed samples, and list of label indexes

    Raises:
      ValueError: If background samples are too short.
    """
    # Pick one of the partitions to choose samples from.
    candidates = self.data_index[mode]

    if how_many == -1:
      sample_count = len(candidates)
    else:
      sample_count = max(0, min(how_many, len(candidates) - offset))
    # Data and labels will be populated and returned.
    data = np.zeros((sample_count, model_settings['fingerprint_size']))
    labels = np.zeros(sample_count)
    desired_samples = model_settings['desired_samples']
    use_background = self.background_data and (mode == 'training')
    pick_deterministically = (mode != 'training')
    # Use the processing graph we created earlier to repeatedly to generate the
    # final output sample data we'll use in training.
    import os
    pid = os.getpid()
    tf.compat.v1.logging.info('[get_data] Starting to process %d samples (offset=%d) [PID=%d]', sample_count, offset, pid)
    for i in range(offset, offset + sample_count):
      tf.compat.v1.logging.info('[get_data] Processing sample %d/%d [PID=%d]', i - offset + 1, sample_count, pid)
      # Pick which audio sample to use.
      if how_many == -1 or pick_deterministically:
        sample_index = i
      else:
        sample_index = np.random.randint(len(candidates))
      sample = candidates[sample_index]
      tf.compat.v1.logging.info('[get_data] Selected file: %s', sample['file'])
      # If we're time shifting, set up the offset for this sample.
      if time_shift > 0:
        time_shift_amount = np.random.randint(-time_shift, time_shift)
      else:
        time_shift_amount = 0
      if time_shift_amount > 0:
        time_shift_padding = [[time_shift_amount, 0], [0, 0]]
        time_shift_offset = [0, 0]
      else:
        time_shift_padding = [[0, -time_shift_amount], [0, 0]]
        time_shift_offset = [-time_shift_amount, 0]
      input_dict = {
          self.wav_filename_placeholder_: sample['file'],
          self.time_shift_padding_placeholder_: time_shift_padding,
          self.time_shift_offset_placeholder_: time_shift_offset,
      }
      # Choose a section of background noise to mix in.
      if use_background or sample['label'] == SILENCE_LABEL:
        background_index = np.random.randint(len(self.background_data))
        background_samples = self.background_data[background_index]
        if len(background_samples) <= model_settings['desired_samples']:
          raise ValueError(
              'Background sample is too short! Need more than %d'
              ' samples but only %d were found' %
              (model_settings['desired_samples'], len(background_samples)))
        background_offset = np.random.randint(
            0, len(background_samples) - model_settings['desired_samples'])
        background_clipped = background_samples[background_offset:(
            background_offset + desired_samples)]
        background_reshaped = background_clipped.reshape([desired_samples, 1])
        if sample['label'] == SILENCE_LABEL:
          background_volume = np.random.uniform(0, 1)
        elif np.random.uniform(0, 1) < background_frequency:
          background_volume = np.random.uniform(0, background_volume_range)
        else:
          background_volume = 0.0
      else:
        background_reshaped = np.zeros([desired_samples, 1])
        background_volume = 0.0
      input_dict[self.background_data_placeholder_] = background_reshaped
      input_dict[self.background_volume_placeholder_] = background_volume
      # If we want silence, mute out the main sample but leave the background.
      if sample['label'] == SILENCE_LABEL:
        input_dict[self.foreground_volume_placeholder_] = 0.0
      else:
        input_dict[self.foreground_volume_placeholder_] = 1.0
      # Generate features locally using AudioPreprocessor
      try:
        data_array = generate_features_locally(
            sample['file'],
            time_shift_padding,
            time_shift_offset,
            desired_samples)
      except Exception as e:
        tf.compat.v1.logging.error(
            f'Failed to generate features for {sample["file"]}: {str(e)}')
        raise

      data[i - offset, :] = data_array
      label_index = self.word_to_index[sample['label']]
      labels[i - offset] = label_index
    tf.compat.v1.logging.info('[get_data] All %d samples processed successfully! Returning data and labels', sample_count)
    return data, labels

  def get_features_for_wav(self, wav_filename, model_settings, sess):
    """Applies the feature transformation process to the input_wav.

    Runs the feature generation process (generally producing a spectrogram from
    the input samples) on the WAV file. This can be useful for testing and
    verifying implementations being run on other platforms.

    Args:
      wav_filename: The path to the input audio file.
      model_settings: Information about the current model being trained.
      sess: TensorFlow session that was active when processor was created.

    Returns:
      Numpy data array containing the generated features.
    """
    desired_samples = model_settings['desired_samples']
    input_dict = {
        self.wav_filename_placeholder_: wav_filename,
        self.time_shift_padding_placeholder_: [[0, 0], [0, 0]],
        self.time_shift_offset_placeholder_: [0, 0],
        self.background_data_placeholder_: np.zeros([desired_samples, 1]),
        self.background_volume_placeholder_: 0.0,
        self.foreground_volume_placeholder_: 1.0,
    }
    # Run the graph to produce the output audio.
    data_tensor = sess.run([self.output_], feed_dict=input_dict)
    return data_tensor

  def get_unprocessed_data(self, how_many, model_settings, mode):
    """Retrieve sample data for the given partition, with no transformations.

    Args:
      how_many: Desired number of samples to return. -1 means the entire
        contents of this partition.
      model_settings: Information about the current model being trained.
      mode: Which partition to use, must be 'training', 'validation', or
        'testing'.

    Returns:
      List of sample data for the samples, and list of labels in one-hot form.
    """
    candidates = self.data_index[mode]
    if how_many == -1:
      sample_count = len(candidates)
    else:
      sample_count = how_many
    desired_samples = model_settings['desired_samples']
    words_list = self.words_list
    data = np.zeros((sample_count, desired_samples))
    labels = []
    with tf.compat.v1.Session(graph=tf.Graph()) as sess:
      wav_filename_placeholder = tf.compat.v1.placeholder(tf.string, [])
      wav_loader = io_ops.read_file(wav_filename_placeholder)
      wav_decoder = tf.audio.decode_wav(
          wav_loader, desired_channels=1, desired_samples=desired_samples)
      foreground_volume_placeholder = tf.compat.v1.placeholder(tf.float32, [])
      scaled_foreground = tf.multiply(wav_decoder.audio,
                                      foreground_volume_placeholder)
      for i in range(sample_count):
        if how_many == -1:
          sample_index = i
        else:
          sample_index = np.random.randint(len(candidates))
        sample = candidates[sample_index]
        input_dict = {wav_filename_placeholder: sample['file']}
        if sample['label'] == SILENCE_LABEL:
          input_dict[foreground_volume_placeholder] = 0.0
        else:
          input_dict[foreground_volume_placeholder] = 1.0
        data[i, :] = sess.run(scaled_foreground, feed_dict=input_dict).flatten()
        label_index = self.word_to_index[sample['label']]
        labels.append(words_list[label_index])
    return data, labels
