input = getDirectory("Input directory");
output = getDirectory("Output directory");
list = getFileList(input);

for (i=0; i < list.length; i++) {
    sample = list[i];
    sample_id = replace(sample, "/", "");
	action(input+sample, output, sample_id); // your function
    }

function action(input, output, fh) {
    run("Grid/Collection stitching", "type=[Positions from file] order=[Defined by TileConfiguration] directory=["+ input + "] layout_file=TileConfiguration.registered.txt fusion_method=[Linear Blending] regression_threshold=0.30 max/avg_displacement_threshold=2.50 absolute_displacement_threshold=3.50 display_fusion computation_parameters=[Save memory (but be slower)] image_output=[Fuse and display]");
    
    saveAs("Tiff", output+fh);
    close();
}
