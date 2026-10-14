# AST chunk review: Pipeline B, 20-chunk sample

> **Status, 2026-10-11:** F1 below is **fixed** (D-008). This sample was drawn
> from the chunker *before* the fix, so it still shows headerless chunks. Your
> review of it documents the bug. To review the fixed chunker, regenerate a
> sample.

Generated 2026-10-11 for the PLAN week-2 task "inspect 20 AST chunks by hand for syntactic integrity".
Population: every chunk the Pipeline B chunker produces from the first 200 seeded instances (11,218 chunks). Sample (seed 7): chunks 1-10 drawn at random from the whole population (what a typical chunk looks like); chunks 11-20 drawn at random from *fragment* types, i.e. anything other than a whole function/class/decorated definition or a `merged` group (where breakage would show). **The second half is deliberately oversampled; its proportions are not the population's.**

Each chunk is shown exactly as it is embedded and placed in the prompt, breadcrumb line included. `parses` = `ast.parse` succeeds once the node's original indentation is restored on line 1 (tree-sitter node text starts at the node's column, so line 1 of a nested block is flush-left while the rest keep their indentation — that is also how the model sees it). For `:split` and leaf fragments a failure is expected.

## Population node-type distribution

| node_type | chunks | share |
|---|---:|---:|
| `merged` | 3,267 | 29.1% |
| `function_definition` | 3,151 | 28.1% |
| `expression_statement` | 939 | 8.4% |
| `if_statement` | 848 | 7.6% |
| `decorated_definition` | 835 | 7.4% |
| `class_definition` | 526 | 4.7% |
| `string_content:split` | 280 | 2.5% |
| `for_statement` | 241 | 2.1% |
| `comment` | 231 | 2.1% |
| `block` | 192 | 1.7% |
| `parameters` | 150 | 1.3% |
| `elif_clause` | 134 | 1.2% |
| `identifier` | 89 | 0.8% |
| `return_statement` | 81 | 0.7% |
| `string_end` | 38 | 0.3% |
| `pair` | 37 | 0.3% |
| `else_clause` | 32 | 0.3% |
| `dictionary` | 24 | 0.2% |
| `string_start` | 22 | 0.2% |
| `with_statement` | 22 | 0.2% |
| `except_clause` | 17 | 0.2% |
| `type` | 17 | 0.2% |
| `try_statement` | 15 | 0.1% |
| `while_statement` | 10 | 0.1% |
| `comparison_operator` | 6 | 0.1% |
| `decorator` | 2 | 0.0% |
| `with_clause` | 2 | 0.0% |
| `assert_statement` | 2 | 0.0% |
| `raise_statement` | 2 | 0.0% |
| `match_statement` | 2 | 0.0% |
| `attribute` | 2 | 0.0% |
| `parenthesized_expression` | 1 | 0.0% |
| `string` | 1 | 0.0% |

Parses (original indentation restored), whole population: **7,197/11,218 (64.2%)**

Chunks below `min_chunk_tokens` (80): **2,563 (22.8%)**; under 20 tokens: **667**. Most common small types: `merged` 1219, `function_definition` 426, `expression_statement` 249, `comment` 230, `class_definition` 92, `identifier` 89

## Findings from the automated pass (read before reviewing)

**F1 — Oversized definitions lose their header (bug against the documented design).**
`src/chunkers/ast_chunker.py:111-113` says an oversized def/class keeps its header
line as context for its children; the code does not. `_collect` descends into
*all* named children, so the name (`identifier`), the parameter list
(`parameters`) and superclasses (`argument_list`) become separate pieces, and the
`def`/`class` keywords (anonymous nodes) appear in no chunk at all. Scale, over
the same 200 instances:
- 815 of 2,164 snippets (37.7%) exceed 500 tokens and are split; they produce
  9,869 of 11,218 chunks (88.0%).
- 258 chunks are a bare header fragment, e.g. #16 is the single word `Snapshots`,
  #19 is a parameter list with no `def`.
- 1,039 `merged` chunks begin with such a fragment, e.g. `MultiVector` followed by
  the class docstring, with no `class` line.
The breadcrumb (`context_4.py :: Snapshots`) partly compensates by naming the
enclosing class/method.

**F2 — First-line indentation.** A nested node's text starts at its column, so
line 1 is flush-left and the remaining lines keep their original indentation
(see #8). Cosmetic for the model, but it makes naive `ast.parse` checks fail.

**F3 — Tiny chunks survive.** 2,563 chunks (22.8%) are below `min_chunk_tokens`
(80) and 667 are under 20 tokens (e.g. #10 `return True`). `_merge_small` only
merges *adjacent* small siblings; a small unit between two large ones stays alone.

**F4 — Breadcrumbs use placeholder paths.** `src/runner.py` passes
`file_path=f"context_{i}.py"`, so breadcrumbs read `context_9.py :: ...` although
the real path (`item["path"]`, e.g. `src/xllm/datasets/base.py`) is available.
Identical for both pipelines, so not a confound, but it discards information the
retriever could use. A `decorated_definition` also appears in trails by type
instead of name (#8, #19).

**Parse rate is not a clean metric here.** Merged chunks start mid-line (after a
dropped keyword), so whether they "parse" is partly luck: `MultiVector` alone is a
valid expression. Judge chunks by eye; the yes/no flags are a hint only.

## How to review

For each chunk tick one box and add a note if needed. Questions to ask:
- Is it a coherent unit (a whole function/class, or a sensible part of one)?
- Is anything cut mid-statement or mid-expression?
- For `merged`: do the merged pieces belong together, or is it an arbitrary grab-bag?
- Is the breadcrumb informative?

---

# Part 1: random sample

---

## 1. `expression_statement` · 266 tokens · parses: yes

- Instance 94: `owkin/fedeca` / `fedeca/fedeca_core.py`
- From snippet `Experiment` in `fedeca/utils/substrafl_utils.py` (2808 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_7.py :: Experiment :: __init__`

```python
# context_7.py :: Experiment :: __init__
"""Initialize an experiment.

        Parameters
        ----------
        ds_client : fl.client.Client
            Federated Learning client object used to register computations.
        strategies : list
            List of strategies to run.
        train_data_nodes : Union[list[TrainDataNode], None]
            List of data nodes for training. If None cannot use the run method
            directly.
        num_rounds_list : list
            List of number of rounds for each strategy.
        metrics_dicts_list : list[dict], optional
            Dict of metric functions, by default None.
        test_data_nodes : list, optional
            List of data nodes for testing, by default None.
        aggregation_node : fl.data.DataNode, optional
            Aggregation node, by default None.
        evaluation_frequency : int, optional
            Frequency of evaluation, by default 1.
        experiment_folder : str, optional
            Folder path for experiment outputs, by default "./experiments".
        clean_models : bool, optional
            Whether to clean models after training, by default False.
        fedeca_path : str, optional
            Path to the FedECA package, by default None.
        algo_dependencies : list, optional
            List of algorithm dependencies, by default [].
        """
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 2. `expression_statement` · 180 tokens · parses: yes

- Instance 155: `YuroFR/freqtrade-modded-crypto-trading-bot` / `tests/optimize/test_hyperopt.py`
- From snippet `HyperoptTools` in `freqtrade/optimize/hyperopt_tools.py` (4869 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_8.py :: HyperoptTools :: decorated_definition :: get_result_table`

```python
# context_8.py :: HyperoptTools :: decorated_definition :: get_result_table
trials[f"Max Drawdown{' (Acct)' if has_account_drawdown else ''}"] = trials.apply(
            lambda x: "{} {}".format(
                round_coin_value(x['max_drawdown_abs'], stake_currency, keep_trailing_zeros=True),
                (f"({x['max_drawdown_account']:,.2%})"
                    if has_account_drawdown
                    else f"({x['max_drawdown']:,.2%})"
                 ).rjust(10, ' ')
            ).rjust(25 + len(stake_currency))
            if x['max_drawdown'] != 0.0 or x['max_drawdown_account'] != 0.0
            else '--'.rjust(25 + len(stake_currency)),
            axis=1
        )
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 3. `for_statement` · 456 tokens · parses: yes

- Instance 46: `IDSIA/automated-cl` / `main.py`
- From snippet `CompatStatefulSelfModMixerModel` in `model_few_shot.py` (3373 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_11.py :: CompatStatefulSelfModMixerModel :: forward`

```python
# context_11.py :: CompatStatefulSelfModMixerModel :: forward
for i in range(self.num_layers):
            x = x.transpose(-2, -1)
            x = x.reshape(slen, bsz * self.hidden_size, num_patch)

            if state is not None:
                x, out_state_tk = self.tk_srwm_layers[i](
                    x,
                    state=(Wy_states[2 * i], Wq_states[2 * i], Wk_states[2 * i], wb_states[2 * i]),
                    get_state=True)
            else:
                x, out_state_tk = self.tk_srwm_layers[i](
                    x,
                    get_state=True)
            # print(x.shape)
            x = x.reshape(slen * bsz, self.hidden_size, num_patch)
            # print(x.shape)

            x = self.tk_mixer_layers[i](x).transpose(1, 2)
            # x = x.reshape(slen, bsz, num_patch, self.hidden_size)
            x = x.reshape(slen, bsz * num_patch, self.hidden_size)

            if state is not None:
                x, out_state_ch = self.ch_srwm_layers[i](
                    x,
                    state=(Wy_states[2 * i + 1], Wq_states[2 * i + 1], Wk_states[2 * i + 1], wb_states[2 * i + 1]),
                    get_state=True)
            else:
                x, out_state_ch = self.ch_srwm_layers[i](
                    x,
                    get_state=True)
            x = x.reshape(slen * bsz, num_patch, self.hidden_size)

            Wy_state_list.append(out_state_tk[0])
            Wq_state_list.append(out_state_tk[1])
            Wk_state_list.append(out_state_tk[2])
            wb_state_list.append(out_state_tk[3])

            Wy_state_list.append(out_state_ch[0])
            Wq_state_list.append(out_state_ch[1])
            Wk_state_list.append(out_state_ch[2])
            wb_state_list.append(out_state_ch[3])

            x = self.ch_mixer_layers[i](x)
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 4. `function_definition` · 152 tokens · parses: yes

- Instance 114: `mpenning/ciscoconfparse2` / `ciscoconfparse2/models_iosxr.py`
- From snippet `BaseCfgLine` in `ciscoconfparse2/ccp_abc.py` (15415 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_12.py :: BaseCfgLine`

```python
# context_12.py :: BaseCfgLine
def replace_text(self, before, after, count=-1) -> str:
        """String replace ``before`` with ``after``

        If the optional argument count is given, only the first count occurrences are replaced.

        This method is substantially faster than ``BaseCfgLine().re_sub()`` for a similar replace operation.

        .. note::

           This will replace the config tex string in-place.

        :return: The replaced config string
        :rtype: str
        """
        self.text = self._text.replace(before, after, count)
        if self.confobj and self.confobj.auto_commit is True:
            self.confobj.ccp_ref.commit()
        return self._text
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 5. `function_definition` · 291 tokens · parses: yes

- Instance 185: `mpenning/ciscoconfparse2` / `tests/test_Ccp_Util.py`
- From snippet `IPv4Obj` in `ciscoconfparse2/ccp_util.py` (7537 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_6.py :: IPv4Obj`

```python
# context_6.py :: IPv4Obj
def __gt__(self, val):
        try:
            for obj in [self, val]:
                for attr_name in ["as_decimal", "as_decimal_network", "prefixlen"]:
                    try:
                        if getattr(obj, attr_name, None) is None:
                            raise RequirementFailure()
                    except (RequirementFailure):
                        error_str = f"Cannot compare {self} with '{type(obj)}'"
                        raise AssertionError(error_str)

            val_prefixlen = int(getattr(val, "prefixlen"))
            self_prefixlen = int(getattr(self, "prefixlen"))
            val_ndec = int(getattr(val, "as_decimal_network"))
            self_ndec = int(getattr(self, "as_decimal_network"))
            val_dec = int(getattr(val, "as_decimal"))
            self_dec = int(getattr(self, "as_decimal"))

            if self_ndec == val_ndec and self_prefixlen == val_prefixlen:
                return self_dec > val_dec

            # for the same network, longer prefixlens sort "higher" than shorter prefixlens
            elif self_ndec == val_ndec:
                return self_prefixlen > val_prefixlen

            else:
                return self_ndec > val_ndec

        except BaseException:
            errmsg = f"{self.__repr__()} cannot compare itself to '{val}'"
            raise ValueError(errmsg)
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 6. `function_definition` · 97 tokens · parses: yes

- Instance 15: `TheCompAce/ShellSpeak` / `main.py`
- From snippet `ShellSpeak` in `modules/shellSpeak.py` (6877 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_2.py :: ShellSpeak`

```python
# context_2.py :: ShellSpeak
async def execute_command(self, command):
        try:
            logging.info(f"Execute Command : {command}")
            result = await self.run_command(command)
            if result.err:
                logging.info(f"Execute Error : {result.err}")
                return False, result
            
            logging.info(f"Execute Output : {result.out}")

            return True, result
        except Exception as e:
            return False, CommandResult("", str(e))
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 7. `function_definition` · 92 tokens · parses: yes

- Instance 111: `m-abr/FCPCodebase` / `world/Robot.py`
- From snippet `Matrix_3x3` in `math_ops/Matrix_3x3.py` (2798 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_1.py :: Matrix_3x3`

```python
# context_1.py :: Matrix_3x3
def get_pitch_deg(self):
        ''' Get angle around the y-axis in degrees, Rotation order: RotZ*RotY*RotX=Rot '''
        return atan2(-self.m[2,0], sqrt(self.m[2,1]*self.m[2,1] + self.m[2,2]*self.m[2,2])) * 180 / pi
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 8. `if_statement` · 166 tokens · parses: yes

- Instance 22: `BobaZooba/xllm` / `src/xllm/experiments/base.py`
- From snippet `BaseDataset` in `src/xllm/datasets/base.py` (2480 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_9.py :: BaseDataset :: decorated_definition :: prepare`

```python
# context_9.py :: BaseDataset :: decorated_definition :: prepare
if eval_data is not None and config.eval_local_path_to_data is not None:
            if len(eval_data) > config.max_eval_samples and config.max_eval_samples > 0:
                train_data += eval_data[config.max_eval_samples :]
                eval_data = eval_data[: config.max_eval_samples]
                logger.info(f"Eval data size truncated to {config.max_eval_samples}")
            else:
                logger.info(f"Eval data size: {len(eval_data)}")

            with open(config.eval_local_path_to_data, mode="w") as file_object:
                for raw_sample in eval_data:
                    file_object.write(json.dumps(raw_sample) + "\n")
        else:
            logger.warning("eval data or eval_local_path_to_data is None")
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 9. `merged` · 144 tokens · parses: **no**

- Instance 26: `AIFSH/NativeSpeaker` / `src/core.py`
- From snippet `AudioProcess` in `src/audio_bgm_split.py` (1313 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_1.py :: AudioProcess :: split`

```python
# context_1.py :: AudioProcess :: split
logger.info("vocal and instruments split done")
temp_manager = TempFileManager()
voice_temp_file = temp_manager.create_temp_file(suffix='.wav')
noise_temp_file = temp_manager.create_temp_file(suffix='.wav')
sf.write(
            voice_temp_file,
            (np.array(wav_vocals) * 32768).astype("int16"),
            self.mp.param["sr"],
        )
sf.write(
            noise_temp_file,
            (np.array(wav_instrument) * 32768).astype("int16"),
            self.mp.param["sr"],
        )
return voice_temp_file.name, noise_temp_file.name
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 10. `return_statement` · 13 tokens · parses: yes

- Instance 172: `andriioreshk1118/python-storage-main` / `google/cloud/storage/bucket.py`
- From snippet `Blob` in `google/cloud/storage/blob.py` (37400 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_11.py :: Blob :: exists`

```python
# context_11.py :: Blob :: exists
return True
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:

---

# Part 2: fragment sample

---

## 11. `expression_statement` · 141 tokens · parses: yes

- Instance 52: `newcastleuniversity/DISPEL` / `dispel/providers/generic/tasks/pinch/steps.py`
- From snippet `TransformUserAcceleration` in `dispel/providers/generic/sensor.py` (890 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_37.py :: TransformUserAcceleration`

```python
# context_37.py :: TransformUserAcceleration
r"""Format accelerometer data to ADS format if not already the case.

    Prior to formatting, linear acceleration and gravity are decoupled
    from acceleration.

    Parameters
    ----------
    level_filter
        An optional :class:`dispel.processing.level.LevelFilter` to determine the
        levels to be transformed. If no filter is provided, all levels will be
        transformed. The ``level_filter`` also accepts :class:`str`,
        :class:`~dispel.data.core.LevelId`\ s and lists of either and passes them
        to a :class:`~dispel.processing.level.LevelFilter` for convenience.
    """
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 12. `expression_statement` · 447 tokens · parses: yes

- Instance 22: `BobaZooba/xllm` / `src/xllm/experiments/base.py`
- From snippet `LMTrainer` in `src/xllm/trainers/lm.py` (1603 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_10.py :: LMTrainer :: __init__`

```python
# context_10.py :: LMTrainer :: __init__
"""
        Initializes an LMTrainer object for training and evaluating language models, with specific considerations
        for handling loss calculation and providing necessary datasets and collators.

        Args:
            config (`Config`):
                A configuration object containing all necessary parameters for the trainer such as model, dataset,
                and training-specific settings.
            model (`Union[PreTrainedModel, PeftModel]`):
                The model that will be trained. Can be any model that inherits from `PreTrainedModel` or `PeftModel`.
            args (`TrainingArguments`):
                The training arguments specifying the training and evaluation details, such as number of epochs,
                batch size, learning rate schedule, etc.
            data_collator (`BaseCollator`):
                The data collator that prepares and formats the batches of data that will be fed to the model
                during training.
            train_dataset (`BaseDataset`):
                The dataset object containing the training data samples.
            ignore_index (`int`):
                Specifies a target value that is ignored during loss computation, allowing certain tokens
                (like padding) to not influence the gradient.
            eval_dataset (`Optional[BaseDataset]`, defaults to `None`):
                The dataset object containing the evaluation data samples. If `None`, evaluation will not be
                performed during training.

        The LMTrainer extends the `Trainer` class from the Transformers library, adding a custom loss computation
        method adapted to the specifics of the training configuration provided in the `Config` object.
        The class takes in a mixed-precision or full-precision model along with training arguments, a data collator
        to format the dataset, and other utilities required for efficient and effective model training.

        Upon initialization, LMTrainer also sets up a criterion for the loss, with consideration for label smoothing
        and ignoring specific index values (like padding) during loss calculation.

        This specialized trainer class includes functionality tailored for language modeling tasks and should be
        used when working with models that perform tasks like text generation or language understanding, where
        specific handling of data and loss computation is required.
        """
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 13. `expression_statement` · 52 tokens · parses: yes

- Instance 60: `BobaZooba/xllm` / `tests/conftest.py`
- From snippet `LORA_FOR_LLAMA_DEFAULT_TARGET_MODULES` in `tests/helpers/constants.py` (46 tokens). Chunk is the **whole** snippet.
- Breadcrumb: `context_6.py`

```python
# context_6.py
LORA_FOR_LLAMA_DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 14. `for_statement` · 229 tokens · parses: yes

- Instance 8: `KoeAI/LLVC` / `minimal_rvc/model.py`
- From snippet `VocalConvertPipeline` in `minimal_rvc/pipeline.py` (4136 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_2.py :: VocalConvertPipeline :: __call__`

```python
# context_2.py :: VocalConvertPipeline :: __call__
for t in opt_ts:
            t = t // self.window * self.window
            if if_f0 == 1:
                audio_opt.append(
                    self._convert(
                        model,
                        embedding_output_layer,
                        net_g,
                        sid,
                        audio_pad[s: t + self.t_pad2 + self.window],
                        pitch[:, s //
                              self.window: (t + self.t_pad2) // self.window],
                        pitchf[:, s //
                               self.window: (t + self.t_pad2) // self.window],
                        index,
                        big_npy,
                        index_rate,
                    )[self.t_pad_tgt: -self.t_pad_tgt]
                )
            else:
                audio_opt.append(
                    self._convert(
                        model,
                        embedding_output_layer,
                        net_g,
                        sid,
                        audio_pad[s: t + self.t_pad2 + self.window],
                        None,
                        None,
                        index,
                        big_npy,
                        index_rate,
                    )[self.t_pad_tgt: -self.t_pad_tgt]
                )
            s = t
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 15. `for_statement` · 174 tokens · parses: yes

- Instance 103: `allenai/Holodeck` / `modules/holodeck.py`
- From snippet `WallObjectGenerator` in `modules/wall_objects.py` (2638 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_6.py :: WallObjectGenerator :: get_initial_state`

```python
# context_6.py :: WallObjectGenerator :: get_initial_state
for door in doors:
            door_boxes = door["doorBoxes"]
            for door_box in door_boxes:
                door_vertices = [(x * 100, z * 100) for (x, z) in door_box]
                door_poly = Polygon(door_vertices)
                door_center = door_poly.centroid
                if room_poly.contains(door_center):
                    door_height = door["assetPosition"]["y"] * 100 * 2
                    x_min, z_min, x_max, z_max = door_poly.bounds
                    initial_state[f"door-{i}"] = ((x_min, 0, z_min), (x_max, door_height, z_max), 0, door_vertices, 1)
                    i += 1
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 16. `identifier` · 11 tokens · parses: yes

- Instance 122: `Weitheskmt/WeiDMD` / `build/lib/weidmd/bopdmd.py`
- From snippet `Snapshots` in `build/lib/weidmd/snapshots.py` (554 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_4.py :: Snapshots`

```python
# context_4.py :: Snapshots
Snapshots
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 17. `if_statement` · 313 tokens · parses: yes

- Instance 111: `m-abr/FCPCodebase` / `world/Robot.py`
- From snippet `Math_Ops` in `math_ops/Math_Ops.py` (3766 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_0.py :: Math_Ops :: decorated_definition :: circle_line_segment_intersection`

```python
# context_0.py :: Math_Ops :: decorated_definition :: circle_line_segment_intersection
if discriminant < 0:  # No intersection between circle and line
            return []
        else:  # There may be 0, 1, or 2 intersections with the segment
            intersections = [
                (cx + (big_d * dy + sign * (-1 if dy < 0 else 1) * dx * discriminant**.5) / dr ** 2,
                cy + (-big_d * dx + sign * abs(dy) * discriminant**.5) / dr ** 2)
                for sign in ((1, -1) if dy < 0 else (-1, 1))]  # This makes sure the order along the segment is correct
            if not full_line:  # If only considering the segment, filter out intersections that do not fall within the segment
                fraction_along_segment = [
                    (xi - p1x) / dx if abs(dx) > abs(dy) else (yi - p1y) / dy for xi, yi in intersections]
                intersections = [pt for pt, frac in zip(
                    intersections, fraction_along_segment) if 0 <= frac <= 1]
            # If line is tangent to circle, return just one point (as both intersections have same location)
            if len(intersections) == 2 and abs(discriminant) <= tangent_tol:
                return [intersections[0]]
            else:
                return intersections
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 18. `if_statement` · 159 tokens · parses: yes

- Instance 23: `spla-tam/SplaTAM` / `scripts/splatam.py`
- From snippet `eval` in `utils/eval_helpers.py` (2958 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_17.py :: eval`

```python
# context_17.py :: eval
if wandb_run is None:
            plot_rgbd_silhouette(color, depth, im, rastered_depth_viz, presence_sil_mask, diff_depth_l1,
                                 psnr, depth_l1, fig_title, plot_dir, 
                                 plot_name=plot_name, save_plot=True)
        elif wandb_save_qual:
            plot_rgbd_silhouette(color, depth, im, rastered_depth_viz, presence_sil_mask, diff_depth_l1,
                                 psnr, depth_l1, fig_title, plot_dir, 
                                 plot_name=plot_name, save_plot=True,
                                 wandb_run=wandb_run, wandb_step=None, 
                                 wandb_title="Eval/Qual Viz")
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 19. `parameters` · 107 tokens · parses: **no**

- Instance 17: `upfusion3d/upfusion` / `control_net/cldm/cldm_dfslt.py`
- From snippet `LatentDiffusion` in `control_net/ldm/models/diffusion/ddpm.py` (8950 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_11.py :: LatentDiffusion :: decorated_definition :: log_images`

```python
# context_11.py :: LatentDiffusion :: decorated_definition :: log_images
(self, batch, N=8, n_row=4, sample=True, ddim_steps=50, ddim_eta=0., return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=True, unconditional_guidance_scale=1., unconditional_guidance_label=None,
                   use_ema_scope=True,
                   **kwargs)
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:


---

## 20. `string_content:split` · 486 tokens · parses: **no**

- Instance 12: `colour-science/colour-visuals` / `utilities/generate_plots.py`
- From snippet `VisualRoschMacAdam` in `colour_visuals/rosch_macadam.py` (1258 tokens). Chunk is a **part** of the snippet.
- Breadcrumb: `context_18.py :: VisualRoschMacAdam`

```python
# context_18.py :: VisualRoschMacAdam

    Create a *Rösch-MacAdam* visual.

    Parameters
    ----------
    cmfs
        Standard observer colour matching functions, default to the
        *CIE 1931 2 Degree Standard Observer*. ``cmfs`` can be of any type or
        form supported by the :func:`colour.plotting.common.filter_cmfs`
        definition.
    illuminant
        Illuminant spectral distribution, default to *CIE Illuminant E*.
        ``illuminant`` can be of any type or form supported by the
        :func:`colour.plotting.common.filter_illuminants` definition.
    model
        Colourspace model, see :attr:`colour.COLOURSPACE_MODELS` attribute for
        the list of supported colourspace models.
    colour
        Colour of the visual, if *None*, the colour is computed from the visual
        geometry.
    opacity
        Opacity of the visual.
    thickness
        Thickness of the visual lines.

    Other Parameters
    ----------------
    kwargs
        See the documentation of the supported conversion definitions.

    Attributes
    ----------
    -   :attr:`~colour_visuals.VisualRoschMacAdam.cmfs`
    -   :attr:`~colour_visuals.VisualRoschMacAdam.illuminant`
    -   :attr:`~colour_visuals.VisualRoschMacAdam.model`
    -   :attr:`~colour_visuals.VisualRoschMacAdam.colour`
    -   :attr:`~colour_visuals.VisualRoschMacAdam.opacity`
    -   :attr:`~colour_visuals.VisualRoschMacAdam.thickness`
    -   :attr:`~colour_visuals.VisualRoschMacAdam.kwargs`

    Methods
    -------
    -   :meth:`~colour_visuals.VisualRoschMacAdam.__init__`
    -   :meth:`~colour_visuals.VisualRoschMacAdam.update`

    Examples
    --------
    >>> import os
    >>> import pylinalg as la
    >>> from colour.utilities import suppress_stdout
    >>> from wgpu.gui.auto import WgpuCanvas
    >>> with suppress_stdout():
    ...     canvas = WgpuCanvas(size=(960, 540))
    ...     scene = gfx.Scene()
    ...     scene.add(
    ...         gfx.Background(
```

- [ ] Good unit  - [ ] Acceptable  - [ ] Broken / incoherent

Notes:

