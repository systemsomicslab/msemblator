import os
import shutil
import glob
import pandas as pd
import time
import logging
import yaml
from msemblator.runners.metfrag_file_processing import creat_metfrag_file
from msemblator.runners.metfrag_struc_cmd import run_metfrag_command
from msemblator.formats.splitting_msp import read_msp
from msemblator.runners.msfinder_struc_cmd import run_msfinder, process_folder
from msemblator.formats.msp_to_ms import convert_msp_file_to_ms
from msemblator.runners.sirius_struc_cmd import run_sirius_struc
from msemblator.summaries.creating_struc_summary import struc_summary
from msemblator.summaries.glacier_struc_summary import run_glacier_structure, write_glacier_spectra
from msemblator.chemistry.converting_data_type import modify_msfinder_config_in_place
from msemblator.utils.struc_utility import clear_folder, clear_folder_except, save_file, generate_unique_filename
from msemblator.scoring.struc_score_normalization import ClippingTransformer
from msemblator.paths import METFRAG_DIR, METFRAG_CONFIG_DIR, LIBRARY_DIR, MSFINDER_DIR, MSFINDER_CONFIG_DIR, PARAMETER_FILE, SIRIUS_DIR, STRUCTURE_MODEL_DIR, WORK_DIR, ensure_runtime_directories
from msemblator import fragments, toolsets


def collect_fragments(result_score_df, selection, config, msp_folder, metfrag_dir, sirius_outputdir, sirius_path,
                      sirius_ok):
    """Fragment tables for the GUI; a failure here never fails the analysis."""
    tables = {}
    try:
        wanted = fragments.wanted_candidates(result_score_df)
        parts = []
        if selection.uses("msfinder"):
            parts.append(fragments.msfinder_fragments(msp_folder))
        if selection.uses("metfrag"):
            parts.append(fragments.metfrag_fragments(metfrag_dir))
        sirius_options = (config.get("structure_prediction") or {}).get("sirius") or {}
        if selection.uses("sirius") and sirius_ok and sirius_options.get("fragments_and_fingerprint"):
            print("SIRIUS fragments and fingerprint start")
            start = time.time()
            sirius_wanted = fragments.wanted_candidates(result_score_df, fragments.SIRIUS_TOP_CANDIDATES, "SIRIUS")
            sirius_fragments, fingerprints = fragments.sirius_annotations(
                sirius_path, os.path.join(sirius_outputdir, "sirius_project.sirius"), sirius_wanted)
            parts.append(sirius_fragments)
            tables["sirius_fingerprints"] = fingerprints
            print(f"SIRIUS fragments and fingerprint complete ({time.time() - start:.0f} s)")
        parts = [p for p in parts if not p.empty]
        if parts:
            tables["structure_fragments"] = fragments.keep_wanted(pd.concat(parts, ignore_index=True), wanted)
    except Exception as e:
        logging.warning(f"Fragment annotations for the GUI were not saved: {e}")
    return tables


# Clear required folders
def structure_elucidation(input_msp, summary_output_dir, name_df, selection=None):
    """Run structure elucidation with the selected tools (a toolsets.ToolSelection).

    Without a selection the default combination of config/toolsets.yaml is used.
    Returns the names of the tools that failed.
    """
    selection = selection or toolsets.resolve_selection(toolsets.STRUCTURE)
    print(f"Running structure elucidation: {selection.describe()}")
    # Set up logging configuration.
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    ensure_runtime_directories()
    current_dir = str(WORK_DIR / "structure")
    msfinder_directorys = os.path.join(str(MSFINDER_DIR), "MSFINDER*")
    msfinder_dirs = glob.glob(msfinder_directorys)
    msfinder_directory = msfinder_dirs[0] if msfinder_dirs else None
    msfinder_folder = os.path.join(current_dir, "msfinder_output")
    library_path = os.path.join(str(LIBRARY_DIR), "MsfinderStructureDB_all.txt")
    msfinder_formula_method_path = os.path.join(str(MSFINDER_CONFIG_DIR), "MsfinderConsoleApp_Param_formula.txt")
    msfinder_structure_method_path = os.path.join(str(MSFINDER_CONFIG_DIR), "MsfinderConsoleApp-Param2_structure.txt")
    msp_folder = os.path.join(current_dir, "msfinder_msp")
    metfrag_parameter_dir = str(METFRAG_CONFIG_DIR)
    metfrag_run_dir = str(METFRAG_DIR)
    ms_dir = os.path.join(current_dir, "sirius", "ms")
    sirius_directory = str(SIRIUS_DIR)
    sirius_outputdir = os.path.join(current_dir, "sirius_output")
    sirius_inputdir = os.path.join(ms_dir, "converted_ms.ms")
    glacier_outputdir = os.path.join(current_dir, "glacier_output")
    sirius_path = os.path.join(sirius_directory, "sirius.exe")
    structure_search_db = os.path.join(str(LIBRARY_DIR), "sirius_structure_db.siriusdb")
    machine_dir = str(STRUCTURE_MODEL_DIR)
    parameter_path = str(PARAMETER_FILE)
    def load_parameters(param_path):
        with open(param_path, 'r', encoding='utf-8') as file:
            params = yaml.safe_load(file)
        return params
    config = load_parameters(parameter_path)

    # Clear required folders.
    metfrag_exclude_items = ["example_paramater.txt", "library_psv_v2.txt", "MetFragCommandLine-2.5.0.jar", "metfrag_StructureDB.txt"]
    clear_folder_except(metfrag_run_dir, metfrag_exclude_items)
    for folder in [msp_folder, ms_dir, msfinder_folder, sirius_outputdir, glacier_outputdir]:
        clear_folder(folder)

    # Ensure necessary folders exist.
    for folder in [msp_folder, metfrag_run_dir, ms_dir, msfinder_folder, sirius_outputdir, glacier_outputdir]:
        if not os.path.exists(folder):
            os.makedirs(folder)


    # A failing tool does not stop the others; failures are returned to the caller.
    failed_steps = []

    if selection.uses("sirius"):
        # SIRIUS Processing
        sirius_start_time = time.time()
        print("SIRIUS processing start")
        try:
            ms_file = convert_msp_file_to_ms(input_msp)
            save_file(sirius_inputdir, ms_file)
            run_sirius_struc(sirius_outputdir, sirius_inputdir, sirius_path, structure_search_db, config)
        except Exception as e:
            logging.error(f"SIRIUS processing failed: {e}")
            failed_steps.append("SIRIUS")
        sirius_end_time = time.time()
        print("SIRIUS processing complete")
        logging.info(f"SIRIUS processing time: {sirius_end_time - sirius_start_time:.2f} seconds")
    
    if selection.uses("metfrag"):
        # MetFrag Processing
        metfrag_start_time = time.time()
        print("MetFrag processing start")
        metfrag_template_path = os.path.join(metfrag_run_dir, "example_paramater.txt")
        try:
            with open(os.path.join(metfrag_parameter_dir, "example_paramater.txt"), 'r', encoding='utf-8') as file:
                lines = file.readlines()
            with open(metfrag_template_path, 'w', encoding='utf-8') as file:
                for line in lines:
                    if line.startswith('FragmentPeakMatchAbsoluteMassDeviation'):
                        line = f'FragmentPeakMatchAbsoluteMassDeviation = {config["structure_prediction"]["metfrag"]["MS2_Da"]}\n'
                    elif line.startswith('FragmentPeakMatchRelativeMassDeviation'):
                        line = f'FragmentPeakMatchRelativeMassDeviation = {config["structure_prediction"]["metfrag"]["MS2_ppm"]}\n'
                    elif line.startswith('MetFragCandidateWriter'):
                        # XLS for the ranking, PSV with the fragment SMILES for the GUI (one run writes both).
                        line = 'MetFragCandidateWriter = XLS,FragmentSmilesPSV\n'
                    file.write(line)

            # Use the template carrying the YAML tolerances written above.
            creat_metfrag_file(
                input_msp,
                metfrag_template_path,
                metfrag_run_dir,
                os.path.join(LIBRARY_DIR, "metfrag_StructureDB.txt")
            )
            run_metfrag_command(metfrag_run_dir)
        except Exception as e:
            logging.error(f"MetFrag processing failed: {e}")
            failed_steps.append("MetFrag")
        print("MetFrag processing complete")
        metfrag_end_time = time.time()
        logging.info(f"MetFrag processing time: {metfrag_end_time - metfrag_start_time:.2f} seconds")
    
    if selection.uses("msfinder"):
        # MS-FINDER Processing 
        msfinder_start_time = time.time()
        print("MS-FINDER processing start")
        try:
            split_data = read_msp(input_msp)
            for filename, content in split_data.items():
                save_file(os.path.join(msp_folder, f"{filename}.msp"), content)
            run_msfinder(msfinder_directory, msp_folder, msfinder_folder, msfinder_formula_method_path, '', config,
                         section="formula_prediction") # Run formula prediction
            process_folder(msp_folder) # Process the MSP files to extract formulas and prepare MS-FINDER input
            clear_folder(msfinder_folder) # Clear formula prediction results to prepare for structure prediction
            run_msfinder(msfinder_directory, msp_folder, msfinder_folder, msfinder_structure_method_path, library_path, config) # Run structure prediction 
        except Exception as e:
            logging.error(f"MSFinder processing failed: {e}")
            failed_steps.append("MS-FINDER")
        print("MS-FINDER processing complete")
        msfinder_end_time = time.time()
        logging.info(f"MSFinder processing time: {msfinder_end_time - msfinder_start_time:.2f} seconds")
    
    # GLACIER Processing (formula + adduct candidates from the GLACIER predicted libraries)
    glacier_features, glacier_rank_column, glacier_spectra = None, None, None
    if selection.uses("glacier"):
        glacier_start_time = time.time()
        print("GLACIER processing start")
        try:
            glacier_features, glacier_rank_column, glacier_spectra = run_glacier_structure(input_msp, glacier_outputdir)
        except Exception as e:
            logging.error(f"GLACIER processing failed: {e}")
            failed_steps.append("GLACIER")
        print("GLACIER processing complete")
        logging.info(f"GLACIER processing time: {time.time() - glacier_start_time:.2f} seconds")

    # Summary Generation
    summary_start_time = time.time()
    print("Generating output files...")
    try:
        result_score_df, summary_smiles_df = struc_summary(
            input_msp, msfinder_folder, machine_dir, sirius_outputdir, metfrag_run_dir, top_n=100, summary_n=config['structure_prediction']['msemblator_output_records'],
            glacier_features=glacier_features, glacier_rank_column=glacier_rank_column, selection=selection
        )
        fragment_tables = collect_fragments(result_score_df, selection, config, msp_folder, metfrag_run_dir,
                                            sirius_outputdir, sirius_path, "SIRIUS" not in failed_steps)
        result_score_df = pd.merge(name_df, result_score_df, left_on = "Updated_NAME", right_on = "filename")
        result_score_df.drop(columns=["Updated_NAME", "filename"], inplace=True)
        result_score_df.rename(columns={"Original_NAME":"filename"},inplace=True)
        
        summary_smiles_df = pd.merge(name_df, summary_smiles_df, left_on = "Updated_NAME", right_on = "filename")
        summary_smiles_df.drop(columns=["Updated_NAME", "filename"], inplace=True)
        summary_smiles_df.rename(columns={"Original_NAME":"filename","Canonical_SMILES":"Top_score_Canonical_SMILES"},inplace=True)

        result_score_file = generate_unique_filename(summary_output_dir, "structure_score.csv")
        summary_smiles_file = generate_unique_filename(summary_output_dir, "structure_summary.csv")
        result_score_df.to_csv(os.path.join(summary_output_dir, result_score_file), index=False)
        summary_smiles_df.to_csv(os.path.join(summary_output_dir, summary_smiles_file), index=False)
        logging.info(f"Summary saved as: {result_score_file} and {summary_smiles_file}")
        if glacier_spectra is not None and not glacier_spectra.empty:
            spectra_file = write_glacier_spectra(glacier_spectra, name_df, summary_output_dir)
            logging.info(f"GLACIER predicted spectra saved as: {spectra_file}")
        for stem, table in fragment_tables.items():
            if not table.empty:
                logging.info(f"Saved {fragments.write_table(table, name_df, summary_output_dir, stem)}")
    except Exception as e:
        # Without a summary there is no structure result, so stop here.
        logging.error(f"Summary generation failed: {e}")
        raise
    summary_end_time = time.time()
    logging.info(f"Summary generation time: {summary_end_time - summary_start_time:.2f} seconds")
    if failed_steps:
        logging.warning(f"Structure elucidation completed with failed steps: {', '.join(failed_steps)}")
    else:
        print("structure elucidation complete")
    return failed_steps
