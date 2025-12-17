//Data Point Class that stores each points attributes efficiently
//This ensures the correct number of attributes, pertaining to the dimensionality found in file
public class Data_Point{
    private final double[] attributes;
    private final int dimensionality;

    //Ensures list does not contain extra doubles beyond dimensions
    public Data_Point(int dimensionality){
            this.dimensionality = dimensionality;
            attributes = new double[dimensionality];
    }

    //Helper Functions
    //Setter for Attributes
    public void setAts(String[] sepAts){
        for(int j = 0; j < dimensionality; j++) {
            //Parse to final, correct variable, a double
            attributes[j] = Double.parseDouble(sepAts[j]);
        }
    }

    //Getter for Attributes (Used to find cluster centers)
    public double[] getAts(){
        return attributes;
    }

    //Prints attributes from point
    public void printAts(){
        //Iterates though all points attributes
        for(int i = 0; i < dimensionality; i++) {
            System.out.print(attributes[i] + " ");
        }
    }
}
