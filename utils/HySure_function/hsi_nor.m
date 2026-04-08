function [ HSI_Nor ] = hsi_nor(HSI_unNor)
HSI_Nor = (HSI_unNor - min(HSI_unNor(:)))/(max(HSI_unNor(:)) - min(HSI_unNor(:)));
end