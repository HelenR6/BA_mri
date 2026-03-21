import mne
# stc = mne.read_source_estimate("/space_lin1/hcp_aging/HCA6682688_V1_MR/analysis/HCA6682688_V1_MR_2_fsaverage_fMRI_CONCAT_ALL_hp0_clean.nii-lh.stc")
stc = mne.read_source_estimate("/space_lin1/quanta/sub-0025/analysis/sub-0025_ses-01_task-rest_space-MNI152NLin2009cAsym_desc-preproc_bold-lh.stc")
print(type(stc))