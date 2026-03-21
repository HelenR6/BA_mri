import nibabel as nib, numpy as np
# x = nib.load("/space_lin1/hcp_aging/fmriresults01/HCA7980095_V1_MR/T1w/T1w_acpc_dc_restore_brain.nii.gz").get_fdata()
x = nib.load("/home/yren/data/BA_fmri/quanta_nii/subjects/sub-0001/mri/brain.nii.gz").get_fdata()

print(np.min(x), np.max(x), np.mean(x), np.std(x))
