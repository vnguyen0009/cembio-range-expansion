input = getDirectory("Input directory");
output = getDirectory("Output directory");
list = getFileList(input);

for (i=0; i < list.length; i++) {
    sample = list[i];
    sample_id = replace(sample, "/", "");
	action(input+sample, output, sample_id); // your function
    }

function action(input, output, fh) {
    run("Grid/Collection stitching", "type=[Filename defined position] order=[Defined by filename         ] grid_size_x=3 grid_size_y=3 tile_overlap=10 first_file_index_x=0 first_file_index_y=0 directory=["+ input + "] file_names=X_{x}_Y_{y}.tif output_textfile_name=TileConfiguration.txt fusion_method=[Linear Blending] regression_threshold=0.30 max/avg_displacement_threshold=2.50 absolute_displacement_threshold=3.50 compute_overlap subpixel_accuracy display_fusion computation_parameters=[Save memory (but be slower)] image_output=[Fuse and display]");
    
    saveAs("Tiff", output+fh);
    close();
}
